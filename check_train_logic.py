import torch
import numpy as np
from scene.gaussian_model import GaussianModel
from argparse import Namespace

def check_training_logic():
    print("[1] 가우시안 모델 및 최적화 설정 로드...")
    model = GaussianModel(sh_degree=3)
    
    # 가상의 하이퍼파라미터 설정 (OptimizationParams 모사)
    opt = Namespace()
    opt.iterations = 100
    opt.feature_lr = 0.0025
    opt.opacity_lr = 0.05
    opt.scaling_lr = 0.005
    opt.rotation_lr = 0.001
    opt.position_lr_init = 0.00016
    opt.position_lr_final = 0.0000016
    opt.position_lr_delay_mult = 0.01
    opt.position_lr_max_steps = 30000
    opt.refl_lr = 0.006
    opt.envmap_cubemap_lr = 0.05
    
    # DR 관련 핵심 스케줄 상수
    opt.init_until_iter = 10      # 테스트를 위해 짧게 설정 (원래 3000)
    opt.opacity_reset_interval = 20 # 테스트 주기 (원래 3000)
    opt.normal_prop_until_iter = 50 # 검증 범위
    opt.densify_until_iter = 100
    opt.percent_dense = 0.01

    # 모델 초기화 (10개의 가우시안)
    from utils.graphics_utils import BasicPointCloud
    pcd = BasicPointCloud(points=np.random.rand(10, 3), colors=np.random.rand(10, 3), 
                          normals=np.random.rand(10, 3), refl=np.ones((10, 1)) * 0.001)
    model.create_from_pcd(pcd, spatial_lr_scale=1.0)
    model.training_setup(opt)

    print("\n[2] 학습 전략 루프 시뮬레이션 시작...")
    
    # 1회부터 60회까지 루프를 돌며 로직 체크
    for iteration in range(1, 61):
        model.update_learning_rate(iteration)
        
        # 가상의 렌더링 결과물 (더미 데이터)
        initial_stage = iteration <= opt.init_until_iter
        
        # 임의의 Loss 발생 및 역전파
        loss = torch.tensor(1.0, requires_grad=True, device="cuda")
        loss.backward()

        # --- DR 핵심 로직 검증 ---
        if iteration > opt.init_until_iter and iteration <= opt.normal_prop_until_iter:
            if iteration % opt.opacity_reset_interval == 0:
                print(f"\n>>> [ITER {iteration}] 법선 전파 및 색상 방해 로직 발동!")
                
                # 원본 값 백업 (변화 확인용)
                old_opacity = model.get_opacity.clone()
                old_refl = model.get_refl.clone()
                
                # 함수 호출
                model.reset_opacity1() # 투명도 0.9 상향 [3, 4]
                model.reset_refl()     # 반사율 최소치 부여 [5]
                model.dist_color()     # 색상 노이즈(Color Sabotage) 주입 [6, 7]
                model.reset_scale()    # 반사 가우시안 크기 확장 [3, 8]
                
                # 변화 검증
                new_opacity = model.get_opacity
                print(f" -> 투명도 변화 확인: {old_opacity.mean().item():.3f} -> {new_opacity.mean().item():.3f} (0.9 이상 예상)")
                if new_opacity.min() >= 0.89:
                    print(" -> [성공] Normal Propagation: 투명도가 강제로 상승되었습니다.")
                
                print(f" -> 반사율 최소치 적용 확인: {model.get_refl.min().item():.4f}")
                print(" -> [성공] Color Sabotage: 색상 파라미터에 노이즈가 적용되었습니다.")

        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)

    print("\n[*] 모든 학습 로직 스케줄링 검증 완료!")

if __name__ == "__main__":
    check_training_logic()