import torch
import numpy as np
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render, reflection, get_refl_color
from utils.graphics_utils import BasicPointCloud

class MockCamera:
    """렌더링 테스트를 위한 가상 카메라 객체"""
    def __init__(self, h, w):
        self.image_height = h
        self.image_width = w
        self.FoVx = 1.01
        self.FoVy = 1.01
        self.world_view_transform = torch.eye(4).cuda()
        self.full_proj_transform = torch.eye(4).cuda()
        self.camera_center = torch.zeros(3).cuda()
        
        # R, T는 렌더링 연산에 쓰이므로 텐서 유지
        self.R = torch.eye(3).cuda()
        self.T = torch.zeros(3).cuda()
        
        # [수정] K는 sample_camera_rays 내부에서 .astype(np.float32)를 사용하므로
        # 반드시 NumPy 배열이어야 합니다.
        self.K = np.eye(3, dtype=np.float32) 
        self.HWK = (h, w, self.K) # 튜플 형태로 전달
    

def test_renderer_pipeline():
    print("[4] 환경 설정 및 모델 초기화...")
    model = GaussianModel(sh_degree=3)
    
    # 가상의 포인트 클라우드 생성 (100개 포인트)
    pcd = BasicPointCloud(
        points=np.random.rand(100, 3),
        colors=np.random.rand(100, 3),
        normals=np.random.rand(100, 3),
        refl=np.ones((100, 1)) * 0.1 # 반사율 0.1 설정
    )
    model.create_from_pcd(pcd, spatial_lr_scale=1.0)
    
    cam = MockCamera(512, 512)
    pipe = type('Args', (), {'debug': False})()
    # 또는 흰색 배경을 사용할 경우
    bg_color = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device="cuda")

    print("\n[5] 수학 함수 검증 (Reflection Math)...")
    v = torch.tensor([[0, 0, -1]], dtype=torch.float32).cuda() # 입사광
    n = torch.tensor([[4]], dtype=torch.float32).cuda()  # 법선
    refl_vec = reflection(v, n)
    # 반사각 공식: v - 2(v·n)n에 따라 [4]이 나와야 함
    print(f" -> 반사 벡터 계산 결과: {refl_vec.cpu().numpy()} (예상: [[4]])")

    print("\n[6] Pass 1 테스트 (Initial Bootstrap Stage)...")
    # 초기 단계는 c3 래스터라이저를 사용하여 기본 RGB만 출력함 [7]
    out_bootstrap = render(cam, model, pipe, bg_color, initial_stage=True)
    if "render" in out_bootstrap and out_bootstrap["render"].shape == (3, 512, 512):
        print(" -> Bootstrap 렌더링 성공 (3채널 출력)")
    else:
        print(" -> [실패] Bootstrap 결과 차원 오류")

    print("\n[8] Pass 2 테스트 (Deferred Reflection Stage)...")
    # DR 단계는 c7을 사용하고 지연 셰이딩을 통해 최종 results 딕셔너리를 반환함 [3, 9]
    try:
        results = render(cam, model, pipe, bg_color, initial_stage=False)
        
        # 논문 규격 딕셔너리 키 확인 [3]
        expected_keys = [
            "render", "refl_strength_map", "normal_map", 
            "refl_color_map", "base_color_map"
        ]
        
        success = True
        for key in expected_keys:
            if key not in results:
                print(f" -> [에러] 결과물에 '{key}'가 누락되었습니다.")
                success = False
            else:
                print(f" -> '{key}' 텐서 확인 완료 (크기: {results[key].shape})")
        
        if success:
            print("\n[*] 렌더링 파이프라인 통합본 검증 성공!")
            print(" -> 가우시안 속성 투영(c7) -> 반사광 쿼리 -> 최종 합성 흐름이 정상입니다.")

    except Exception as e:
        print(f" -> [실패] DR 렌더링 중 오류 발생: {e}")

if __name__ == "__main__":
    test_renderer_pipeline()