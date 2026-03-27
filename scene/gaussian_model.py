# scene/gaussian_model.py

import torch
from torch import nn
import numpy as np
import os
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation, strip_symmetric, build_scaling_rotation
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud

# [DR 추가] 설치한 환경 맵 인코더 모듈 임포트 [1]
from cubemapencoder import CubemapEncoder

class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize

        # [DR 추가] 반사율을 0~1 사이로 제어하기 위한 활성화 함수 정의 [1]
        self.refl_activation = torch.sigmoid
        self.inverse_refl_activation = inverse_sigmoid

    def __init__(self, sh_degree : int):
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree  
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        
        # [DR 추가] 반사 강도 및 환경 맵 변수 초기화 [2]
        self._refl_strength = torch.empty(0) # 각 가우시안의 반사율 파라미터
        self.env_map = None                  # 장면 전체를 담당하는 학습 가능한 환경 맵
        self.init_refl_value = 1e-3          # 반사율 초기값 설정

        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.setup_functions()

    # [DR 수정] 체크포인트(Capture) 시 반사 강도 텐서 포함 [2]
    def capture(self):
        return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self._refl_strength, # 추가
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
        )

    # [DR 수정] 체크포인트 복원(Restore) 시 반사 강도 로드 [3]
    def restore(self, model_args, training_args):
        (self.active_sh_degree, 
        self._xyz, 
        self._features_dc, 
        self._features_rest,
        self._scaling, 
        self._rotation, 
        self._opacity,
        self._refl_strength, # 추가
        self.max_radii2D, 
        xyz_gradient_accum, 
        denom,
        opt_dict, 
        self.spatial_lr_scale) = model_args
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        self.optimizer.load_state_dict(opt_dict)


    def set_opacity_lr(self, lr):
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "opacity":
                param_group['lr'] = lr
            
    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)
    
    # [DR 추가] 활성화된 반사 강도 값 접근 [4]
    @property
    def get_refl(self):
        return self.refl_activation(self._refl_strength)
    
    # [DR 추가] 환경 맵 객체 접근 [4]
    @property
    def get_envmap(self):
        return self.env_map

    # [DR 추가] 가우시안의 가장 짧은 축을 법선 벡터(Normal)로 반환하는 핵심 함수 [4]
    def get_min_axis(self, cam_o):
        pts = self.get_xyz
        p2o = cam_o[None] - pts # 포인트에서 카메라를 향하는 방향
        scales = self.get_scaling
        rots = build_rotation(self._rotation) # 쿼터니언을 회전 행렬로 변환
        
        # 가우시안 타원체 중 스케일이 가장 작은 축의 인덱스 탐색
        min_axis_id = torch.argmin(scales, dim=-1)
        
        # 회전 행렬에서 해당 축(최소축) 벡터 추출
        indices = min_axis_id.view(-1, 1, 1).expand(-1, 3, 1)
        normals = torch.gather(rots, 2, indices).squeeze(-1)
        
        # 법선이 카메라 시선 방향과 일치하도록 뒤집기 (Normal Flip)
        dot = torch.sum(normals * p2o, dim=-1, keepdim=True)
        normals = torch.where(dot < 0, -normals, normals)
        return normals

    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def create_from_pcd(self, pcd : BasicPointCloud, spatial_lr_scale : float):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        
        # RGB2SH의 결과인 fused_color의 첫 번째 차원(포인트 개수)만 사용합니다.
        # 1. RGB 값을 SH(Spherical Harmonics) 계수로 변환 (결과 크기: [N, 3])
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())

        # 2. SH 특징량 텐서 생성
        # shape[0]인 N(포인트 개수)을 첫 번째 차원으로 설정하여 [N, 3, 16] 크기의 텐서 생성
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()

        # 3. 첫 번째 SH 계수(DC term)에 변환된 색상 값 할당
        features[:, :, 0] = fused_color

        # 4. 초기화된 포인트 개수 출력
        print("Number of points at initialisation : ", fused_point_cloud.shape[0]) 
        # (참고: 위 print문에서도 .shape 뒤에 [0]을 붙여주는 것이 가독성 면에서 더 좋습니다.)




        dist2 = torch.clamp_min(distCUDA2(torch.tensor(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        opacities = inverse_sigmoid(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))
        
        # [DR 추가] 가우시안 생성 시 반사 강도를 아주 낮은 값(1e-3)으로 초기화 [2]
        refls = inverse_sigmoid(self.init_refl_value * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        
        # [DR 추가] 반사율 파라미터 등록
        self._refl_strength = nn.Parameter(refls.requires_grad_(True))
        
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        
        # [DR 추가] 학습 가능한 환경 맵 생성 (기본 해상도 128) [2]
        self.env_map = CubemapEncoder(output_dim=3, resolution=128).cuda()

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        # [DR 수정] Optimizer의 파라미터 그룹에 반사율과 환경 맵 추가 [2]
        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"},
            # 가우시안별 반사율 학습률 적용
            {'params': [self._refl_strength], 'lr': training_args.refl_lr, "name": "refl"},
            # 환경 맵 학습률 적용
            {'params': list(self.env_map.parameters()), 'lr': training_args.envmap_cubemap_lr, "name": "env"}
        ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling for the (one) axial step of the optimization '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        
        # _features_dc는 [N, 1, 3] 구조이므로 1*2 인덱스를 사용하거나 
        # 간단하게 flatten된 전체 크기로 루프를 돕니다.
        for i in range(self._features_dc.shape[1] * self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
            
        # _features_rest는 [N, 15, 3] 구조이므로 1*2 인덱스를 사용합니다.
        for i in range(self._features_rest.shape[1] * self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
            
        l.append('opacity')
        
        # [DR 추가] 반사율 필드 (정상적으로 들어가 있습니다)
        l.append('refl') 
        
        # _scaling은 [N, 3] 구조이므로 인덱스 1을 사용합니다.
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
            
        # _rotation은 [N, 4] 구조이므로 인덱스 1을 사용합니다.
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
            
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        # [DR 추가] 저장 시 반사 데이터 포함
        refls = self._refl_strength.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        # [DR 수정] refl을 포함한 속성 병합
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, refls, scale, rotation), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)
        
        # [DR 추가] 환경 맵 파라미터는 .ply 파일과 별도로 .map 파일로 저장 [3]
        if self.env_map is not None:
            torch.save(self.env_map.state_dict(), path.replace('.ply', '.map'))

    def load_ply(self, path, *args, **kwargs): # [수정] TypeError 해결을 위해 *args 추가
        plydata = PlyData.read(path)

        
        # 어떤 엘리먼트들이 있는지 확인 (터미널 출력용)
        print(f"PLY Elements: {plydata.elements}") 
        
        # 'vertex'라는 이름의 엘리먼트를 찾아서 로드 (더 안전한 방법)
        vertex_element = next(e for e in plydata.elements if e.name == 'vertex')
        
        xyz = np.stack((np.asarray(vertex_element["x"]),
                        np.asarray(vertex_element["y"]),
                        np.asarray(vertex_element["z"])),  axis=1)
     
        opacities = np.asarray(vertex_element["opacity"])[..., np.newaxis]
        
        # [DR 속성] 반사 강도 로드
        refls = np.asarray(vertex_element["refl"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(vertex_element["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(vertex_element["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(vertex_element["f_dc_2"])

        extra_f_names = [p.name for p in vertex_element.properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        
        # SH 차원 검증 (필요 시 주석 해제하여 사용)
        # assert len(extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
        
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(vertex_element[attr_name])
            
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))
        self.active_sh_degree = self.max_sh_degree

        scale_names = [p.name for p in vertex_element.properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(vertex_element[attr_name])

        rot_names = [p.name for p in vertex_element.properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(vertex_element[attr_name])

        # [환경 맵 로드] .map 파일이 있으면 로드
        map_path = path.replace('.ply', '.map')
        if os.path.exists(map_path):
            print(f" -> Loading EnvMap from {map_path}")
            # 이미 클래스에 CubemapEncoder가 임포트되어 있어야 합니다.
            # from utils.refl_utils import CubemapEncoder 
            self.env_map = CubemapEncoder(output_dim=3, resolution=128).cuda()
            self.env_map.load_state_dict(torch.load(map_path))

        # PyTorch 파라미터 등록
        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._refl_strength = nn.Parameter(torch.tensor(refls, dtype=torch.float, device="cuda").requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))

    # --- [DR 추가] 가우시안 상태 관리 함수들 (학습 중 특정 주기에 호출) ---
    ### reset_opicity0 함수 추가


    def reset_opacity0(self):
        """
        매우 투명한(0.01 미만) 가우시안들의 불투명도를 0.01ㄴ로 고정하여 
        학습 후반부의 노이즈를 정리합니다. [13]
        """
        RESET_V = 0.01
        opacity_old = self.get_opacity # 현재 불투명도 [N, 1]
        
        # 1. 0.01보다 작은(투명한) 가우시안 마스크 생성
        o_msk = (opacity_old < RESET_V).flatten()
        
        # 2. 모든 값을 0.01에 해당하는 logit 값으로 채운 새 텐서 생성
        # inverse_sigmoid는 보통 utils/general_utils.py에 정의되어 있습니다.
        opacities_new = torch.ones_like(opacity_old) * inverse_sigmoid(torch.tensor([RESET_V]).cuda())
        
        # 3. 원래 0.01보다 컸던(불투명했던) 애들은 기존 값 유지
        # ~o_msk는 마스크의 반전(0.01 이상인 애들)
        opacities_new[~o_msk] = self._opacity[~o_msk]
        
        # 4. 옵티마이저 내 파라미터 교체 및 업데이트
        res = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        if "opacity" in res:
            self._opacity = res["opacity"]
            
        print(f" -> [reset_opacity0] {o_msk.sum().item()}개의 투명 가우시안 정리 완료.")



    # [DR 추가] 모든 가우시안의 불투명도를 최소 0.9로 상향 (Normal Propagation 핵심) [1, 3]
    def reset_opacity1(self, exclusive_msk = None):
        RESET_V = 0.9
        opacity_old = self.get_opacity
        o_msk = (opacity_old > RESET_V).flatten()
        if exclusive_msk is not None:
            o_msk = torch.logical_or(o_msk, exclusive_msk)
        opacities_new = torch.ones_like(opacity_old) * inverse_sigmoid(torch.tensor([RESET_V]).cuda())
        opacities_new[o_msk] = self._opacity[o_msk]
        
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        if "opacity" in optimizable_tensors:
            self._opacity = optimizable_tensors["opacity"]


    def reset_opacity1_strategy2(self):
        """
        [DR 전략 2] 특정 값으로 리셋하는 대신, 현재 불투명도에 1.5배를 곱해 
        전체적으로 불투명도를 강화합니다. (Clamping으로 0.99 상한선 유지)
        """
        RESET_B = 1.5
        opacity_old = self.get_opacity # 현재 [N, 1] 형태의 불투명도 (0~1 사이)

        # 1. 현재 값에 1.5배를 곱하고, 최대 0.99를 넘지 않게 제한(clamp)합니다.
        # 그 후 다시 logit 공간(inverse_sigmoid)으로 보냅니다.
        opacities_new = inverse_sigmoid((opacity_old * RESET_B).clamp(0, 0.99))

        # 2. 옵티마이저의 텐서를 새 값으로 교체합니다.
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        
        if "opacity" in optimizable_tensors:
            self._opacity = optimizable_tensors["opacity"]
            
        print(f" -> [strategy2] 모든 가우시안 불투명도 {RESET_B}배 강화 완료.")

    
    
    # [DR 추가] 반사 강도 강제 재설정 함수 [7]
    def reset_refl(self, exclusive_msk=None):
        """
        반사 강도(Refl Strength)를 초기값(init_refl_value) 이상으로 보장합니다.
        너무 낮아진 반사도를 끌어올려 Deferred Reflection 학습을 돕습니다.
        """
        # 1. 현재 반사도와 초기 설정값 중 더 큰 값을 선택하여 새 텐서 생성
        refl_new = inverse_sigmoid(torch.max(self.get_refl, torch.ones_like(self.get_refl) * self.init_refl_value))
        
        # [선택 사항] 원본처럼 특정 영역을 보호하고 싶다면 추가 (없어도 무방)
        if exclusive_msk is not None:
            refl_new[exclusive_msk] = self._refl_strength[exclusive_msk]    
        # 2. 옵티마이저 파라미터 교체
        res = self.replace_tensor_to_optimizer(refl_new, "refl")
        
        # 3. 안전성 체크 (에러 방지용)
        if "refl" in res:
            self._refl_strength = res["refl"]
            
        print(f" -> [reset_refl] 반사 강도 재설정 완료.")

    # [DR 추가] SH 색상에 의도적인 노이즈를 섞어 반사 학습을 유도 (Color Sabotage) [7]
    
    #[dist_rot 함수 추가]
    def dist_rot(self):
        """
        [DR 추가] 일반 가우시안의 회전(Rotation)에 노이즈를 주어 
        더 유연한 기하학적 학습을 유도합니다. 반사 가우시안은 보존합니다.
        """
        REFL_MSK_THR = 0.1
        
        # 1. 반사 마스크 (0.1보다 큰 애들 보호)
        refl_msk = (self.get_refl.flatten() > REFL_MSK_THR).view(-1, 1)
        
        # 2. 현재 회전값 복사 및 노이즈(0.08) 추가
        rot = self.get_rotation.clone()
        # rotation_activation(쿼터니언 정규화)을 거쳐 유효한 회전값 생성
        dist_rot = self.rotation_activation(rot + torch.randn_like(rot) * 0.08)
        
        # 3. 반사 가우시안은 원래대로 복구 (torch.where 사용)
        final_rot = torch.where(refl_msk, rot, dist_rot)
        
        # 4. 최적화 도구 업데이트
        res = self.replace_tensor_to_optimizer(final_rot, "rotation")
        if "rotation" in res:
            self._rotation = res["rotation"]
            
        print(f" -> [dist_rot] {refl_msk.sum().item()}개의 반사 가우시안 회전 보존 및 나머지 노이즈 주입.")



    def dist_color(self, exclusive_msk = None):
            REFL_MSK_THR = 0.05
            DIST_RANGE = 0.4
            
            # 1. 반사 마스크 생성 [N]
            refl_val = self.get_refl.flatten()
            refl_msk = (refl_val > REFL_MSK_THR)
            
            if exclusive_msk is not None:
                # exclusive_msk가 [N, 1]일 수 있으므로 flatten 처리
                exclusive_msk = exclusive_msk.flatten()
                refl_msk = torch.logical_or(refl_msk, exclusive_msk)
            
            # 2. 색상 텐서 가져오기 [N, 1, 3] 및 노이즈 생성
            dcc = self._features_dc.clone()
            dist_dcc = dcc + (torch.rand_like(dcc) * DIST_RANGE * 2 - DIST_RANGE)
            
            # 3. [핵심 해결] torch.where를 사용하여 마스크 적용
            # refl_msk를 [N, 1, 1]로 변환하여 [N, 1, 3] 텐서에 브로드캐스팅합니다.
            refl_msk_expanded = refl_msk.view(-1, 1, 1)
            
            # 마스크가 True인 곳(반사 가우시안)은 dcc(원본) 유지, False인 곳은 dist_dcc(노이즈) 선택
            final_dcc = torch.where(refl_msk_expanded, dcc, dist_dcc)
            
            # 4. 최적화 도구에 반영
            # [주의] replace_tensor_to_optimizer를 두 번 호출하지 않도록 한 번만 호출합니다.
            res = self.replace_tensor_to_optimizer(final_dcc, "f_dc")
            if "f_dc" in res:
                self._features_dc = res["f_dc"]
                
            print(f" -> [dist_color] {refl_msk.sum().item()}개의 반사 가우시안 색상 보존 완료.")

    # [DR 추가] 법선 전파를 위해 반사 가우시안의 축 크기 일시 확장 [7]
    # [원본 1] 기본 확장 전략 (단순 1.5배)
    def enlarge_refl_scales(self, ret_raw = True, ENLARGE_SCALE=1.5, REFL_MSK_THR = 0.02, exclusive_msk = None):
        refl_msk = self.get_refl.flatten() < REFL_MSK_THR
        if exclusive_msk is not None:
            refl_msk = torch.logical_or(refl_msk, exclusive_msk)
        scales = self.get_scaling
        min_axis_id = torch.argmin(scales, dim = -1, keepdim=True)
        rmin_axis = (torch.ones_like(scales)*ENLARGE_SCALE).scatter(1, min_axis_id, 1)
        if ret_raw:
            scale_new = self.scaling_inverse_activation(scales*rmin_axis)
            scale_new[refl_msk] = self._scaling[refl_msk]
        else:
            scale_new = scales*rmin_axis
            scale_new[refl_msk] = scales[refl_msk]
        return scale_new
    
    # [원본 2] 평면화 확장 전략 (1.36배 + 가장 긴 축 기준)
    def enlarge_refl_scales_strategy2(self, ret_raw = True, ENLARGE_SCALE=1.36, REFL_MSK_THR = 0.02, exclusive_msk = None):
        refl_msk = self.get_refl.flatten() < REFL_MSK_THR
        if exclusive_msk is not None:
            refl_msk = torch.logical_or(refl_msk, exclusive_msk)
        scales = self.get_scaling
        min_axis_id = torch.argmin(scales, dim = -1, keepdim=True)
        rmin_axis = torch.zeros_like(scales).scatter(1, min_axis_id, 1) # 001
        rmax2_axis = 1 - rmin_axis # 110
        smax = torch.max(scales, dim=-1, keepdim=True).values.expand_as(scales)
        scale_new = smax*rmax2_axis*ENLARGE_SCALE+scales*rmin_axis
        if ret_raw:
            scale_new = self.scaling_inverse_activation(scale_new)
            scale_new[refl_msk] = self._scaling[refl_msk]
        else:
            scale_new[refl_msk] = scales[refl_msk]
        return scale_new

    # [원본 3] 실제로 적용하는 메인 함수
    def reset_scale(self, exclusive_msk = None):
        # 원본은 여기서 기본 enlarge_refl_scales를 호출합니다.
        scale_new = self.enlarge_refl_scales(ret_raw=True, exclusive_msk=exclusive_msk)
        
        optimizable_tensors = self.replace_tensor_to_optimizer(scale_new, "scaling")
        if "scaling" not in optimizable_tensors: return
        self._scaling = optimizable_tensors["scaling"]



    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                # [필수] 리스트의 첫 번째 요소로 접근
                old_param = group['params'][0]
                stored_state = self.optimizer.state.get(old_param, None)
                
                if stored_state is not None:
                    stored_state["exp_avg"] = torch.zeros_like(tensor)
                    stored_state["exp_avg_sq"] = torch.zeros_like(tensor)
                    del self.optimizer.state[old_param]
                    
                    # [필수] 리스트 구조 [ ] 를 유지하며 Parameter 할당
                    group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                    self.optimizer.state[group["params"][0]] = stored_state
                    optimizable_tensors[group["name"]] = group["params"][0]
                else:
                    group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                    optimizable_tensors[group["name"]] = group["params"][0]
                    
        return optimizable_tensors



    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == "env": continue # 환경 맵은 Pruning에서 제외
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        # [DR 추가] 반사 파라미터에도 Pruning 적용
        self._refl_strength = optimizable_tensors["refl"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == "env": continue
            assert len(group["params"]) == 1
            
            extension_tensor = tensors_dict[group["name"]]
            # [수정] group['params'] -> group['params'][0]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            
            if stored_state is not None:
                # 상태값(Momentum 등) 확장
                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                # [수정] 이전 상태 삭제 및 갱신 시 [0] 사용
                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                # [수정] 최적화 상태가 없는 경우에도 [0] 사용
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    # [수정] 매개변수 순서에서 new_refl을 두 번째 자리로 옮깁니다.
    def densification_postfix(self, new_xyz, new_refl, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation):
        # [DR 수정] 딕셔너리 'd'의 키와 위에서 받은 변수명을 정확히 매칭시킵니다.
        d = {"xyz": new_xyz,
            "refl": new_refl,  # 이제 정확히 2차원 데이터가 들어옵니다.
            "f_dc": new_features_dc, # 이제 정확히 3차원 데이터가 들어옵니다.
            "f_rest": new_features_rest,
            "opacity": new_opacities,
            "scaling" : new_scaling,
            "rotation" : new_rotation} 

        optimizable_tensors = self.cat_tensors_to_optimizer(d)

        self._xyz = optimizable_tensors["xyz"]
        self._refl_strength = optimizable_tensors["refl"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        # 통계치 초기화 (사용자님의 코드처럼 을 붙여 1차원 유지)
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda") 
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda") 
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda") 





    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        # 1. 현재 (이미 복제되어 늘어난) 가우시안 모델의 전체 포인트 개수를 가져옵니다.
        n_init_points = self.get_xyz.shape[0]

        # 2. [핵심] 현재 모델 크기에 맞는 빈 그래디언트 텐서를 생성하고 기존 값을 복사합니다.
        # 이 과정을 거쳐야 100,000개(grads)와 100,746개(self.get_xyz)의 차이를 메울 수 있습니다. [1]
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()

        # 3. 이제 크기가 맞춰진 padded_grad를 사용하여 마스크를 생성합니다.
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                            torch.max(self.get_scaling, dim=1).values > self.percent_dense * scene_extent)

        # 4. 새로운 가우시안 속성 생성 (분할 로직)
        stds = self.get_scaling[selected_pts_mask].repeat(N,1)
        means = torch.zeros((stds.size(0), 3), device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N,1,1)
        
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N,1) / (0.8*N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N,1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N,1,1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N,1,1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N,1)
        # [DR 추가] 분할되는 가우시안에 기존 반사 데이터 복사 [2]
        new_refl = self._refl_strength[selected_pts_mask].repeat(N,1)

        # 5. 후처리 및 옵티마이저 업데이트 (new_refl은 두 번째 인자) [2, 3]
        self.densification_postfix(new_xyz, new_refl, new_features_dc, new_features_rest, new_opacity, new_scaling, new_rotation)

        # 6. 분할된 기존 포인트 제거
        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool)))
        self.prune_points(prune_filter)





    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values <= self.percent_dense * scene_extent)
        
        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]
        # [DR 추가] 복제되는 가우시안에 기존 반사 데이터 복사
        new_refl = self._refl_strength[selected_pts_mask]

        self.densification_postfix(new_xyz, new_refl, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation)

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)

        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
        self.prune_points(prune_mask)

        torch.cuda.empty_cache()

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter,:2], dim=-1, keepdim=True)
        self.denom[update_filter] += 1