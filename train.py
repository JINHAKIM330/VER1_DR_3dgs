import os
import torch
from random import randint
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, network_gui, render_env_map
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state, get_expon_lr_func
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

'''
# [참고] 추가적인 에러 방지를 위해 아래 가용성 체크 로직도 함께 넣는 것이 좋습니다.
try:
    from fused_ssim import fused_ssim
    FUSED_SSIM_AVAILABLE = True
except:
    FUSED_SSIM_AVAILABLE = False

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False

'''



def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    
    # [원본 변수 이식] 학습 단계 제어용 상수들
    INIT_UNITIL_ITER = opt.init_until_iter # 보통 3000
    FR_OPTIM_FROM_ITER = opt.feature_rest_from_iter
    # 법선 전파 구간 설정 (보통 24000 + @)
    NORMAL_PROP_UNTIL_ITER = opt.normal_prop_until_iter + opt.longer_prop_iter 
    OPAC_LR0_INTERVAL = opt.opac_lr0_interval # 보통 200 (LR 제어 주기)
    DENSIFIDATION_INTERVAL_WHEN_PROP = opt.densification_interval_when_prop # 보통 500
    
    TOT_ITER = opt.iterations + opt.longer_prop_iter + 1
    DENSIFY_UNTIL_ITER = opt.densify_until_iter + opt.longer_prop_iter

    # 환경 마스크 사용 여부 (원본 기능)
    USE_ENV_SCOPE = opt.use_env_scope
    if USE_ENV_SCOPE:
        center = [float(c) for c in opt.env_scope_center]
        ENV_CENTER = torch.tensor(center, device='cuda')
        ENV_RADIUS = opt.env_scope_radius
        REFL_MSK_LOSS_W = 0.4

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, TOT_ITER), desc="Training progress")
    first_iter += 1

    # 내부 유틸리티: 범위 밖 가우시안 마스크
    def get_outside_msk():
        return None if not USE_ENV_SCOPE else \
            torch.sum((gaussians.get_xyz - ENV_CENTER[None])**2, dim=-1) > ENV_RADIUS**2

    iteration = first_iter
    while iteration < TOT_ITER:
        iter_start.record()
        gaussians.update_learning_rate(iteration)

        # SH 차수 증가
        if iteration > FR_OPTIM_FROM_ITER and iteration % 1000 == 0:
            gaussians.oneupSHdegree()
        
        # Bootstrap 단계 확인
        initial_stage = iteration <= INIT_UNITIL_ITER

        # 카메라 샘플링
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))

        # 렌더링
        if (iteration - 1) == debug_from:
            pipe.debug = True
        render_pkg = render(viewpoint_cam, gaussians, pipe, background, initial_stage=initial_stage)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        # 손실 함수 계산
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))

        # 환경 마스크 손실 추가 (물체 밖 반사 억제)
        if USE_ENV_SCOPE and 'refl_strength_map' in render_pkg:
            refls = gaussians.get_refl
            refl_msk_loss = refls[get_outside_msk()].mean()
            loss += REFL_MSK_LOSS_W * refl_msk_loss

        loss.backward()
        iter_end.record()

        with torch.no_grad():
            # 진행 상황 업데이트
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.7f}", "Pts": f"{gaussians.get_xyz.shape[0]}"})
                progress_bar.update(10)

            # 밀도 제어 및 리셋 스케줄링 (핵심 구간)
            if iteration < DENSIFY_UNTIL_ITER:
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                # 1. 구간별 밀도 제어 간격 설정
                if iteration <= INIT_UNITIL_ITER:
                    opacity_reset_intval = 3000
                    densification_interval = 100
                elif iteration <= NORMAL_PROP_UNTIL_ITER:
                    opacity_reset_intval = 3000
                    densification_interval = DENSIFIDATION_INTERVAL_WHEN_PROP # 500
                else:
                    opacity_reset_intval = 3000
                    densification_interval = 100
                
                # 2. Densify & Prune 실행
                if iteration > opt.densify_from_iter and iteration % densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold)

                # 3. 교차 리셋 로직 (청소 vs 전파)
                HAS_RESET0 = False
                outside_msk = get_outside_msk()
                
                # [주기적 청소] 3000, 6000...
                if iteration % opacity_reset_intval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    HAS_RESET0 = True
                    gaussians.reset_opacity0()
                    gaussians.reset_refl(exclusive_msk=outside_msk)

                # [중요: Opacity LR 제어] 가우시안 기하 구조 고정/해제
                if OPAC_LR0_INTERVAL > 0 and (INIT_UNITIL_ITER < iteration <= NORMAL_PROP_UNTIL_ITER) and iteration % OPAC_LR0_INTERVAL == 0:
                    gaussians.set_opacity_lr(opt.opacity_lr)

                # [주기적 전파] 리셋 주기가 아닌 1000단위 (4000, 5000...)
                if (INIT_UNITIL_ITER < iteration <= NORMAL_PROP_UNTIL_ITER) and iteration % 1000 == 0:
                    if not HAS_RESET0:
                        gaussians.reset_opacity1(exclusive_msk=outside_msk)
                        gaussians.dist_color(exclusive_msk=outside_msk)
                        gaussians.reset_scale(exclusive_msk=outside_msk) # Strategy2 실행됨
                        
                        # 전파가 끝나면 다시 LR을 0으로 만들어 구조 고정
                        if OPAC_LR0_INTERVAL > 0 and iteration != NORMAL_PROP_UNTIL_ITER:
                            gaussians.set_opacity_lr(0.0)

            # 최적화 단계
            if iteration < TOT_ITER:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

            # 저장 및 리포트
            if iteration in saving_iterations or iteration == TOT_ITER - 1:
                print(f"\n[ITER {iteration}] Saving Gaussians")
                scene.save(iteration)
            if iteration in checkpoint_iterations:
                print(f"\n[ITER {iteration}] Saving Checkpoint")
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

        iteration += 1

    progress_bar.close()
    print("\nTraining complete.")





# [추가] 출력 경로 설정 및 Tensorboard 로거 초기화 함수 [2]
def prepare_output_and_logger(args):
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str = os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # 출력 폴더 생성 및 설정 저장
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Tensorboard 기록기 생성
    tb_writer = None
    if TENSORBOARD_FOUND: # 상단에 정의된 변수 확인 필요
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

# [추가] 학습 상태 보고 및 테스트 뷰 검증 함수 [3, 4]
def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene, renderFunc, renderArgs, train_test_exp):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # 특정 반복 횟수마다 테스트 이미지 렌더링 및 저장 [4, 5]
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()},
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    image = torch.clamp(renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])          
                print(f"\n[ITER {iteration}] Evaluating {config['name']}: L1 {l1_test:.5f} PSNR {psnr_test:.5f}")






def validation_report(iteration, scene, render_func, background):
    # 환경 맵 학습 상태 시각화 및 테스트 뷰 검증 로직 (생략 가능)
    pass

if __name__ == "__main__":
    # 인자 파서 설정 시작
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    
    # [에러 해결] 누락된 핵심 학습 제어 인자들 추가
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    
    # 7,000회 및 30,000회 등 특정 시점에 테스트/저장을 수행하기 위한 리스트 인자들 [1]
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument('--disable_viewer', action='store_true', default=False)
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    
    # [DR 추가 인자]
    # lambda_dssim 등은 OptimizationParams에 이미 포함되어 있을 수 있으나, 
    # 명시적으로 추가해도 무방합니다.
    # parser.add_argument('--lambda_dssim', type=float, default=0.2)

    args = parser.parse_args(sys.argv[1:])
    
    # 최종 반복 횟수를 저장 리스트에 추가
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)

    # 시스템 상태 초기화 (난수 생성 등) [2]
    safe_state(args.quiet)

    # 네트워크 뷰어(Network GUI) 서버 시작
    if not args.disable_viewer:
        network_gui.init(args.ip, args.port)

    # 비정상 기울기 감지 설정
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    
    # 실제 학습 함수 호출 - 이제 args.test_iterations를 정상적으로 참조합니다 [2]
    training(lp.extract(args), op.extract(args), pp.extract(args), 
             args.test_iterations, 
             args.save_iterations, 
             args.checkpoint_iterations, 
             args.start_checkpoint, 
             args.debug_from)

    print("\nTraining complete.")


 