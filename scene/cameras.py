import torch
from torch import nn
import numpy as np
from utils.graphics_utils import getWorld2View2, getProjectionMatrix, getProjectionMatrixCorrect
from utils.general_utils import PILtoTorch
import math

class Camera(nn.Module):
    def __init__(self, resolution, colmap_id, R, T, FoVx, FoVy, depth_params, image, invdepthmap,
                 image_name, uid,
                 trans=np.array([0.0, 0.0, 0.0]), scale=1.0, 
                 data_device = "cuda", HWK = None, gt_refl_mask = None,
                 train_test_exp = False, is_test_dataset = False, is_test_view = False
                 ):
        super(Camera, self).__init__()

        self.uid = uid
        self.colmap_id = colmap_id
        self.R = R
        self.T = T
        self.FoVx = FoVx
        self.FoVy = FoVy
        self.image_name = image_name
        self.refl_mask = gt_refl_mask

        try:
            self.data_device = torch.device(data_device)
        except Exception as e:
            self.data_device = torch.device("cuda")

        # 1. 이미지 로드 및 해상도 확정
        if image is not None:
            resized_image_rgb = PILtoTorch(image, resolution)
            gt_image = resized_image_rgb[:3, ...]
            self.original_image = gt_image.clamp(0.0, 1.0).to(self.data_device)
            
            # [교정] PyTorch는 [C, H, W] 순서이므로 1=H, 2=W입니다.
            self.image_height = self.original_image.shape[1]
            self.image_width = self.original_image.shape[2]

            if resized_image_rgb.shape[0] == 4:
                self.alpha_mask = resized_image_rgb[3:4, ...].to(self.data_device)
            else: 
                self.alpha_mask = torch.ones_like(resized_image_rgb[0:1, ...].to(self.data_device))
        elif HWK is not None:
            # 이미지가 없을 때(Viewer 모드) HWK에서 가져옴
            self.image_height = int(HWK[0]) 
            self.image_width = int(HWK[1])

        self.zfar = 100.0
        self.znear = 0.01
        self.trans = trans
        self.scale = scale

        # 2. 행렬 설정
        self.world_view_transform = torch.tensor(getWorld2View2(R, T, trans, scale)).transpose(0, 1).cuda()

        if HWK is None:
            focal = self.image_height / (2.0 * math.tan(self.FoVy * 0.5))
            self.HWK = torch.tensor([float(self.image_height), float(self.image_width), focal, focal, self.image_width/2, self.image_height/2], device="cuda")
            self.projection_matrix = getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy).transpose(0,1).cuda()
        else:
            self.HWK = HWK
            # [교정] HWK가 [H, W, fx, fy, cx, cy] 라면 fx=HWK[2], fy=HWK[3] 입니다.
            # 만약 HWK 길이가 3이라면 [H, W, focal]이므로 둘 다 HWK[2]를 씁니다.
            fx = HWK[2]
            fy = HWK[3] if HWK.shape[0] > 3 else HWK[2]
            self.projection_matrix = getProjectionMatrixCorrect(self.znear, self.zfar, HWK, fx, fy).transpose(0,1).cuda()

        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]

        self.R = torch.tensor(self.R, dtype=torch.float32, device='cuda')
        self.T = torch.tensor(self.T, dtype=torch.float32, device='cuda')

class MiniCam:
    def __init__(self, width, height, fovy, fovx, znear, zfar, world_view_transform, full_proj_transform):
        self.image_width = width
        self.image_height = height    
        self.FoVy = fovy
        self.FoVx = fovx
        self.znear = znear
        self.zfar = zfar
        self.world_view_transform = world_view_transform
        self.full_proj_transform = full_proj_transform
        view_inv = torch.inverse(self.world_view_transform)
        self.camera_center = view_inv[3, :3] # 원본 인덱싱 준수 [5]