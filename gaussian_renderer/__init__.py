import torch
import math
import torch.nn.functional as F
import diff_gaussian_rasterization_c3  # 초기 단계용 3채널 래스터라이저
import diff_gaussian_rasterization_c7  # DR 단계용 7채널 래스터라이저
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh
from utils.general_utils import sample_camera_rays, get_env_rayd1, get_env_rayd2

# [DR 추가] 반사 벡터 계산 함수 (논문 공식 3 반영)
# 공식: v_refl = v - 2n(v · n) [1]
def reflection(rayd, normal):
    refl = rayd - 2 * normal * torch.sum(rayd * normal, dim=-1, keepdim=True)
    return refl

# [DR 추가] 환경 맵(큐브맵)에서 반사 색상 샘플링 [1, 2]
def sample_cubemap_color(rays_d, env_map):
    H, W = rays_d.shape[:2]
    # 환경 맵 쿼리 후 0~1 사이 색상 값으로 변환
    outcolor = torch.sigmoid(env_map(rays_d.reshape(-1, 3)))
    outcolor = outcolor.reshape(H, W, 3).permute(2, 0, 1) # [3, H, W]
    return outcolor

# [DR 추가] 픽셀 단위 지연 셰이딩 통합 함수
def get_refl_color(envmap, HWK, R, T, normal_map):
    rays_d = sample_camera_rays(HWK, R, T) # 픽셀별 시선 방향 v
    rays_d = reflection(rays_d, normal_map) # 반사 방향 v_refl 계산
    return sample_cubemap_color(rays_d, envmap)

# [DR 추가] 학습 중 환경 맵 시각화
def render_env_map(pc: GaussianModel):
    env_cood1 = sample_cubemap_color(get_env_rayd1(512, 1024), pc.get_envmap)
    env_cood2 = sample_cubemap_color(get_env_rayd2(512, 1024), pc.get_envmap)
    return {'env_cood1': env_cood1, 'env_cood2': env_cood2}

def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, 
           scaling_modifier = 1.0, initial_stage = False, more_debug_infos = False):
    
    # 2D 좌표 기울기 추적 설정
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    imH, imW = int(viewpoint_camera.image_height), int(viewpoint_camera.image_width)

    # 래스터라이저 설정 함수
    def get_setting(Setting):
        # [중요 수정] DR용 래스터라이저는 'bg' 인자를 받지 않으므로 삭제하여 TypeError 해결
        return Setting(
            image_height=imH,
            image_width=imW,
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            scale_modifier=scaling_modifier,
            viewmatrix=viewpoint_camera.world_view_transform,
            projmatrix=viewpoint_camera.full_proj_transform,
            sh_degree=pc.active_sh_degree,
            campos=viewpoint_camera.camera_center,
            prefiltered=False,
            debug=pipe.debug
        )

    # 배경색 맵 생성 (DR용 래스터라이저는 bg_map 인자를 통해 배경 처리)
    bg_map_const = bg_color[:, None, None].cuda().expand(3, imH, imW)

    # --- Pass 1: 초기 학습 단계 (Bootstrap Stage) ---
    if initial_stage:
        rasterizer_c3 = diff_gaussian_rasterization_c3.GaussianRasterizer(
            get_setting(diff_gaussian_rasterization_c3.GaussianRasterizationSettings))
        
        base_color, _radii = rasterizer_c3(
            means3D = pc.get_xyz, means2D = screenspace_points, shs = pc.get_features,
            colors_precomp = None, opacities = pc.get_opacity, scales = pc.get_scaling,
            rotations = pc.get_rotation, cov3D_precomp = None, bg_map = bg_map_const)
        
        return {
            "render": base_color,
            "viewspace_points": screenspace_points,
            "visibility_filter" : _radii > 0,
            "radii": _radii
        }

    # --- Pass 2: 본격적인 Deferred Reflection 단계 ---
    # 가우시안의 최소축을 법선(N)으로 추출 [2, 3]
    normals = pc.get_min_axis(viewpoint_camera.camera_center)
    refl_ratio = pc.get_refl
    
    # 7채널 입력 구성: [Dummy(3) + Normal(3) + Refl(1)]
    # (기본 색상은 rasterizer 내부의 SH 연산을 통해 별도로 처리됨)
    input_ts = torch.cat([torch.zeros_like(normals), normals, refl_ratio], dim=-1)
    
    # 7채널용 배경 맵 (RGB 3채널 + 나머지 4채널은 0)
    bg_map_c7 = torch.cat([bg_map_const, torch.zeros(4, imH, imW, device='cuda')], dim=0)

    rasterizer_c7 = diff_gaussian_rasterization_c7.GaussianRasterizer(
        get_setting(diff_gaussian_rasterization_c7.GaussianRasterizationSettings))
    
    out_ts, _radii = rasterizer_c7(
        means3D = pc.get_xyz, means2D = screenspace_points, shs = pc.get_features,
        colors_precomp = input_ts, opacities = pc.get_opacity, scales = pc.get_scaling,
        rotations = pc.get_rotation, cov3D_precomp = None, bg_map = bg_map_c7)

    # 렌더링된 스크린 공간 맵 분리 [2, 4]
    base_color = out_ts[:3, ...]      # C(v)
    refl_strength = out_ts[6:7, ...]  # R(v)
    normal_map = out_ts[3:6, ...].permute(1, 2, 0) # N(v)
    # 법선 정규화
    normal_map = normal_map / (torch.norm(normal_map, dim=-1, keepdim=True) + 1e-6)

    # 지연 반사 합성 공식 적용: C'(v) = (1 - R(v))C(v) + R(v)E(v_refl) [1]
    refl_color = get_refl_color(pc.get_envmap, viewpoint_camera.HWK, viewpoint_camera.R, viewpoint_camera.T, normal_map)
    final_image = (1 - refl_strength) * base_color + refl_strength * refl_color

    # 모든 결과물을 딕셔너리 형태로 반환
    results = {
        "render": final_image,               # 최종 결과 이미지 C'
        "refl_strength_map": refl_strength,  # 반사 강도 맵 R
        "normal_map": normal_map.permute(2, 0, 1), # 법선 맵 N
        "refl_color_map": refl_color,        # 반사광 색상 E
        "base_color_map": base_color,        # 기본 가우시안 색상 C
        "viewspace_points": screenspace_points,
        "visibility_filter" : _radii > 0,
        "radii": _radii
    }
    return results