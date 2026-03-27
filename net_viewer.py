import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import torch
from scene import Scene
from scene.cameras import Camera
import cv2, sys
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
from utils.system_utils import searchForMaxIteration
from gaussian_renderer import render

from utils.loss_utils import ssim
from lpipsPyTorch import lpips
import math
import struct
import time
import gaussian_renderer.network as net
import numpy as np


def render_network(dataset : ModelParams, iteration : int, pipeline : PipelineParams, skip_train : bool, skip_test : bool):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

        num_pts = gaussians.get_xyz.shape[0]
        print(f" -> [DEBUG] {num_pts} Gaussians loaded successfully.")
        if num_pts == 0:
            print("!!! ERROR: No points found. Check your load_ply function !!!")
            return

        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        pts = gaussians.get_xyz.cpu().numpy()
        center = np.mean(pts, axis=0).tolist()
        min_pos = np.min(pts, axis=0)
        max_pos = np.max(pts, axis=0)
        radius = float(np.linalg.norm(max_pos - min_pos))

        cameras = scene.getTestCameras()
        if len(cameras) == 0:
            cameras = scene.getTrainCameras()
        
        if len(cameras) == 0:
            print("Error: No cameras found.")
            return

        example_view = cameras[0]
        
        # [수정] fovX, fovY를 명확하게 선언 (NameError 방지)
        fovX = float(example_view.FoVx)
        fovY = float(example_view.FoVy)

        def get_val(data, idx, default=0.0):
            try:
                val = data[idx]
                return float(val.item() if torch.is_tensor(val) else val)
            except:
                return float(default)

        h_img = example_view.image_height
        w_img = example_view.image_width
        calc_focal_x = w_img / (2.0 * math.tan(fovX * 0.5))
        calc_focal_y = h_img / (2.0 * math.tan(fovY * 0.5))

        if hasattr(example_view, 'HWK') and example_view.HWK is not None:
            raw_hwk = example_view.HWK
        else:
            raw_hwk = [h_img, w_img, calc_focal_x, calc_focal_y]

        h_val = get_val(raw_hwk, 0, h_img)
        w_val = get_val(raw_hwk, 1, w_img)
        fx_val = get_val(raw_hwk, 2, calc_focal_x)
        fy_val = get_val(raw_hwk, 3, calc_focal_y)
        cx_val = get_val(raw_hwk, 4, w_val / 2)
        cy_val = get_val(raw_hwk, 5, h_val / 2)
        
        while net.conn is None:
            print('wait for client...')
            net.try_connect()
            time.sleep(1)
          
        info = struct.pack('ii', int(w_val), int(h_val))
        net.send(info)
        info = struct.pack('ffff', *center, radius)
        net.send(info)

        while net.conn is not None:
            try:
                message = net.read()
                if not message: break
                pst_mode = struct.unpack('i', message)[0]
                
                pose_msg = net.read()
                if not pose_msg: break
                campose = np.frombuffer(pose_msg, dtype=np.float32).reshape(4,4)
                campose = np.linalg.inv(campose)

                R = campose[:3,:3]
                T = campose[:3,3:].squeeze(-1)
                
                device = "cuda"
                pure_hwk_tensor = torch.tensor([h_val, w_val, fx_val, fy_val, cx_val, cy_val], device=device)

                # [수정] 정의된 fovX, fovY 사용
                view = Camera(
                    resolution=-1,
                    colmap_id=0,
                    R=R,
                    T=T,
                    FoVx=fovX,
                    FoVy=fovY,
                    depth_params=None,
                    image=None,
                    invdepthmap=None,
                    image_name="viewer",
                    uid=0,
                    HWK=pure_hwk_tensor,
                    data_device=device
                )     
                
                res = render(view, gaussians, pipeline, background)
                
                if pst_mode == 0:
                    image = res["render"]
                elif pst_mode == 1:
                    image = res.get("refl_strength_map", torch.zeros(1, int(h_val), int(w_val), device=device)).expand(3,-1,-1)
                elif pst_mode == 2:
                    image = res.get("base_color_map", torch.zeros(3, int(h_val), int(w_val), device=device))
                elif pst_mode == 3:  
                    image = res.get("refl_color_map", torch.zeros(3, int(h_val), int(w_val), device=device))
                elif pst_mode == 4:  
                    image = res.get("normal_map", torch.zeros(3, int(h_val), int(w_val), device=device)) * 0.5 + 0.5
                else:
                    image = res["render"]

                net.send(torch.clamp(image, min=0, max=1.0).permute(1, 2, 0).flatten().contiguous().cpu().numpy().astype('float32').tobytes())
            except Exception as e:
                print(f"Connection error: {e}")
                import traceback
                traceback.print_exc()
                break

if __name__ == "__main__":
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    
    # safe_state 초기화 시 iteration 폴더가 없을 경우에 대한 예외 처리
    safe_state(args.quiet)

    net.init('127.0.0.1', 12357)
    render_network(model.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_test)