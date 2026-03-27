import torch
from scene import Scene
import os
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False

def render_set(model_path, name, iteration, views, gaussians, pipeline, background, train_test_exp, separate_sh):
    # 결과가 저장될 기본 경로 설정
    base_path = os.path.join(model_path, name, "ours_{}".format(iteration))
    render_path = os.path.join(base_path, "renders")
    gts_path = os.path.join(base_path, "gt")
    
    # [DR 추가] 반사광 및 법선 맵 저장 폴더
    refl_path = os.path.join(base_path, "refl_color")
    normal_path = os.path.join(base_path, "normals")

    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)
    makedirs(refl_path, exist_ok=True)
    makedirs(normal_path, exist_ok=True)

    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        # 렌더링 수행 (딕셔너리 전체를 받음)
        render_pkg = render(view, gaussians, pipeline, background, use_trained_exp=train_test_exp, separate_sh=separate_sh)
        
        rendering = render_pkg["render"]
        gt = view.original_image[0:3, :, :]

        # [DR 추가] 반사광 성분 및 법선 맵 추출 (존재할 경우)
        refl_color = render_pkg.get("refl_color", None)
        normal_map = render_pkg.get("normal", None)

        if train_test_exp:
            rendering = rendering[..., rendering.shape[-1] // 2:]
            gt = gt[..., gt.shape[-1] // 2:]

        # 최종 이미지 저장
        torchvision.utils.save_image(rendering, os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
        torchvision.utils.save_image(gt, os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))
        
        # [DR 추가] 반사광 성분 저장
        if refl_color is not None:
            torchvision.utils.save_image(refl_color, os.path.join(refl_path, '{0:05d}'.format(idx) + ".png"))
            
        # [DR 추가] 법선 맵 저장
        if normal_map is not None:
            # 법선 맵은 보통 [-1, 1] 범위이므로 시각화를 위해 [0, 1]로 변환
            normal_vis = (normal_map + 1.0) / 2.0
            torchvision.utils.save_image(normal_vis, os.path.join(normal_path, '{0:05d}'.format(idx) + ".png"))

def render_sets(dataset : ModelParams, iteration : int, pipeline : PipelineParams, skip_train : bool, skip_test : bool, separate_sh: bool):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        
        # Scene 생성 시 가우시안 모델이 자동으로 load_ply를 호출함
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        if not skip_train:
             render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), gaussians, pipeline, background, dataset.train_test_exp, separate_sh)

        if not skip_test:
             render_set(dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), gaussians, pipeline, background, dataset.train_test_exp, separate_sh)

if __name__ == "__main__":
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    
    # Argument 관리
    args.train_test_exp = False # 필요 시 argument로 관리
    
    print("Rendering " + args.model_path)
    safe_state(args.quiet)

    render_sets(model.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_test, SPARSE_ADAM_AVAILABLE)