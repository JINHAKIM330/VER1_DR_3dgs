import torch
import numpy as np
from scene.gaussian_model import GaussianModel
from utils.graphics_utils import BasicPointCloud
# 함수 인자 구조에 따라 수정이 필요할 수 있음
from utils.general_utils import sample_camera_rays, get_env_rayd1

def test_loading():
    print("[3] 가우시안 모델 초기화 테스트...")
    try:
        model = GaussianModel(sh_degree=3)
        print(" -> 모델 객체 생성 성공.")
    except Exception as e:
        print(f" -> [실패] 모델 생성 중 에러: {e}")
        return

    print("\n[4] 반사 파라미터 및 환경 맵 확인...")
    pcd = BasicPointCloud(
        points=np.random.rand(100, 3),
        colors=np.random.rand(100, 3),
        normals=np.random.rand(100, 3),
        refl=np.ones((100, 1)) * 0.001  # 라이브러리 수정 여부 확인 필요
    )
    
    model.create_from_pcd(pcd, spatial_lr_scale=1.0)
    
    # 텐서 필드명 확인 (일반적으로 _refl_strength 또는 _refl)
    if hasattr(model, '_refl_strength'):
        print(f" -> 반사 강도 텐서 확인: {model._refl_strength.shape}")
    else:
        print(" -> [주의] _refl_strength 필드가 없습니다. 필드명을 확인하세요.")

    if hasattr(model, 'env_map') and model.env_map is not None:
        print(f" -> 환경 맵(CubemapEncoder) 로드 성공: {type(model.env_map)}")
    else:
        print(" -> [에러] env_map이 초기화되지 않았습니다.")

    print("\n[5] utils 수학 로직(Ray Sampling) 테스트...")
    H, W = 512, 512
    # 수정: 함수 내에서 .astype을 사용하므로 Numpy array로 선언
    K = np.array([
        [500.0, 0.0, 256.0],
        [0.0, 500.0, 256.0],
        [0.0, 0.0, 1.0]
    ])
    
    # 수정: 함수 정의에 맞게 HWK를 튜플로 묶음
    HWK = (H, W, K)
    
    R = torch.eye(3).cuda()
    T = torch.zeros(3).cuda()
    
    try:
        # 인자 전달 방식 확인 요망: (H, W, K) vs H, W, K
        rays_d = sample_camera_rays(HWK,R,T) 
        print(f" -> 카메라 레이 생성 성공: {rays_d.shape}")
        
        env_rays = get_env_rayd1(128, 256)
        print(f" -> 환경 맵 시각화 레이 생성 성공: {env_rays.shape}")
    except Exception as e:
        print(f" -> [실패] 수학 로직 실행 중 에러: {e}")

    print("\n[*] 모든 수정사항 점검이 완료되었습니다.")

if __name__ == "__main__":
    test_loading()