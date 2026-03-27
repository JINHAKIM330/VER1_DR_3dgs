# utils/general_utils.py

import torch
import sys
from datetime import datetime
import numpy as np
import random
import open3d as o3d # write2ply_norgb에서 사용

def inverse_sigmoid(x):
    return torch.log(x/(1-x))

def PILtoTorch(pil_image, resolution):
    resized_image_PIL = pil_image.resize(resolution)
    tensor = torch.from_numpy(np.array(resized_image_PIL)) / 255.0
    if len(tensor.shape) == 3:
        return tensor.permute(2, 0, 1)
    else:
        return tensor[None, ...]

def get_expon_lr_func(lr_init, lr_final, lr_delay_steps=0, lr_delay_mult=1.0, max_steps=1000000):
    def helper(step):
        if step < 0 or (lr_init == 0.0 and lr_final == 0.0): return 0.0
        t = np.clip(step / max_steps, 0, 1)
        log_lerp = np.exp(np.log(lr_init) * (1 - t) + np.log(lr_final) * t)
        return log_lerp
    return helper

def strip_lowerdiag(L):
    uncertainty = torch.zeros((L.shape, 6), dtype=torch.float, device="cuda")
    uncertainty[:, 0] = L[:, 0, 0]
    uncertainty[:, 1] = L[:, 0, 1]
    uncertainty[:, 2] = L[:, 0, 2]
    uncertainty[:, 3] = L[:, 1, 1]
    uncertainty[:, 4] = L[:, 1, 2]
    uncertainty[:, 5] = L[:, 2, 2]
    return uncertainty

def strip_symmetric(sym):
    return strip_lowerdiag(sym)

def build_rotation(r):
    norm = torch.sqrt(r[:,0]*r[:,0] + r[:,1]*r[:,1] + r[:,2]*r[:,2] + r[:,3]*r[:,3])
    q = r / norm[:, None]
    R = torch.zeros((q.size(0), 3, 3), device='cuda')
    r, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R[:, 0, 0] = 1 - 2 * (y*y + z*z); R[:, 0, 1] = 2 * (x*y - r*z); R[:, 0, 2] = 2 * (x*z + r*y)
    R[:, 1, 0] = 2 * (x*y + r*z); R[:, 1, 1] = 1 - 2 * (x*x + z*z); R[:, 1, 2] = 2 * (y*z - r*x)
    R[:, 2, 0] = 2 * (x*z - r*y); R[:, 2, 1] = 2 * (y*z + r*x); R[:, 2, 2] = 1 - 2 * (x*x + y*y)
    return R

def build_scaling_rotation(s, r):
    L = torch.zeros((s.shape, 3, 3), dtype=torch.float, device="cuda")
    R = build_rotation(r)
    L[:,0,0], L[:,1,1], L[:,2,2] = s[:,0], s[:,1], s[:,2]
    return R @ L

def safe_state(silent):
    old_f = sys.stdout
    class F:
        def __init__(self, silent): self.silent = silent
        def write(self, x):
            if not self.silent:
                if x.endswith("\n"): old_f.write(x.replace("\n", " [{}]\n".format(str(datetime.now().strftime("%d/%m %H:%M:%S")))))
                else: old_f.write(x)
        def flush(self): old_f.flush()
    sys.stdout = F(silent)
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    torch.cuda.set_device(torch.device("cuda:0"))

# --- 교수님께서 주신 정밀 로직 및 호환성 함수 추가 ---

# in: X,K / out: X,K+K*2*order
def positional_encoding(pts, order):
    if order == 0: return pts
    exps = torch.exp2(torch.tensor(range(order))).to(pts.device)
    out_tensor = [pts]
    for e in exps:
        out_tensor.append(torch.sin(e*pts))
        out_tensor.append(torch.cos(e*pts))
    out_tensor = torch.cat(out_tensor, dim=-1)
    return out_tensor

def get_pencoding_len(dim, order):
    return dim*(1+2*order)

def write2ply_norgb(pts, save_path):
    rgbs = np.ones_like(pts)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(rgbs)
    print('write ply file...')
    o3d.io.write_point_cloud(save_path, pcd, write_ascii=True)
    print('point cloud generate complete')

# env_map: 16,7
env_rayd1 = None
def init_envrayd1(H,W):
    i, j = np.meshgrid(
        np.linspace(-np.pi, np.pi, W, dtype=np.float32),
        np.linspace(0, np.pi, H, dtype=np.float32),
        indexing='xy'
    )
    xy1 = np.stack([i, j], axis=2)
    z = np.cos(xy1[..., 1])
    x = np.sin(xy1[..., 1])*np.cos(xy1[...,0])
    y = np.sin(xy1[..., 1])*np.sin(xy1[...,0])
    global env_rayd1
    env_rayd1 = torch.tensor(np.stack([x,y,z], axis=-1)).cuda()

def get_env_rayd1(H,W):
    if env_rayd1 is None:
        init_envrayd1(H,W)
    return env_rayd1

env_rayd2 = None
def init_envrayd2(H,W):
    gy, gx = torch.meshgrid(torch.linspace( 0.0 + 1.0 / H, 1.0 - 1.0 / H, H, device='cuda'), 
                            torch.linspace(-1.0 + 1.0 / W, 1.0 - 1.0 / W, W, device='cuda'))
    
    sintheta, costheta = torch.sin(gy*np.pi), torch.cos(gy*np.pi)
    sinphi, cosphi     = torch.sin(gx*np.pi), torch.cos(gx*np.pi)
    
    reflvec = torch.stack((
        sintheta*sinphi, 
        costheta, 
        -sintheta*cosphi
        ), dim=-1)
    global env_rayd2
    env_rayd2 = reflvec

def get_env_rayd2(H,W):
    if env_rayd2 is None:
        init_envrayd2(H,W)
    return env_rayd2

pixel_camera = None




def sample_camera_rays(HWK, R, T):
    # HWK가 3개보다 많을 경우, 앞의 3개(H, W, Focal)만 가져옵니다.
    H_in = float(HWK[0])
    W_in = float(HWK[1])
    K_in = float(HWK[2]) # Focal
    
    # 나머지 로직은 동일...
    
    # 1. H, W를 정수로 확실히 변환
    H = int(H_in.item()) if torch.is_tensor(H_in) else int(H_in)
    W = int(W_in.item()) if torch.is_tensor(W_in) else int(W_in)
    
    # 2. K_in이 행렬인지 숫자(focal)인지 판별하여 처리
    if torch.is_tensor(K_in):
        K_np = K_in.cpu().numpy()
    else:
        K_np = np.array(K_in)

    # 만약 K가 숫자(0차원)라면, 초점거리라고 가정하고 3x3 행렬을 만듭니다.
    if K_np.ndim == 0:
        focal = float(K_np)
        K_np = np.array([
            [focal, 0, W / 2.0],
            [0, focal, H / 2.0],
            [0, 0, 1.0]
        ], dtype=np.float32)
    
    R_fixed = R.T 
    
    global pixel_camera
    if pixel_camera is None or pixel_camera.shape[0] != H or pixel_camera.shape[1] != W:
        i, j = np.meshgrid(np.arange(W, dtype=np.float32),
                           np.arange(H, dtype=np.float32),
                           indexing='xy')
        
        xy1 = np.stack([i, j, np.ones_like(i)], axis=2)
        # 이제 K_np는 무조건 2차원 행렬이므로 inv가 작동합니다.
        K_inv = np.linalg.inv(K_np.astype(np.float32))
        pixel_camera = np.dot(xy1, K_inv.T)
        pixel_camera = torch.tensor(pixel_camera).float().cuda()

    # 나머지 레이 계산 (기존과 동일)
    rays_o = (-R_fixed.T @ T.unsqueeze(-1)).flatten()
    pixel_world = (pixel_camera - T[None, None]).reshape(-1, 3) @ R_fixed
    rays_d = pixel_world - rays_o[None]
    rays_d = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)
    
    return rays_d.reshape(H, W, 3)