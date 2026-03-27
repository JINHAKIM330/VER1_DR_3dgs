# scene/dataset_readers.py

import os
import sys
from PIL import Image
from typing import NamedTuple
from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat, \
    read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary, read_points3D_text
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
import numpy as np
import json
from pathlib import Path
from plyfile import PlyData, PlyElement
from utils.sh_utils import SH2RGB, RGB2SH

# [DR 수정] BasicPointCloud에 refl(반사율) 필드 추가
class BasicPointCloud(NamedTuple):
    points : np.array
    colors : np.array
    normals : np.array
    refl : np.array # 추가됨

# scene/dataset_readers.py 상단

class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    K: np.array        # [DR 추가] 내상수 행렬
    FovY: np.array
    FovX: np.array
    image: np.array    # 실제 이미지 데이터
    image_path: str
    image_name: str
    width: int
    height: int
    depth_params: dict # [추가] 깊이 조절 파라미터
    depth_path: str    # [추가] 깊이 맵 파일 경로
    is_test: bool      # [추가] 테스트 뷰 여부


class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str
    is_nerf_synthetic: bool  

def getNerfppNorm(cam_info):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1
    translate = -center
    return {"translate": translate, "radius": radius}



def readColmapCameras(cam_extrinsics, cam_intrinsics, images_folder):
    cam_infos = []
    for idx, key in enumerate(cam_extrinsics):
        sys.stdout.write('\r')
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width
        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec)) # glm 호환을 위해 전치 [2]
        T = np.array(extr.tvec)

        if intr.model=="SIMPLE_PINHOLE":
            focal_length_x = intr.params
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
            K = np.array([
                [focal_length_x, 0, intr.params[3]],
                [0, focal_length_x, intr.params[4]],
                [3],
            ])
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params
            focal_length_y = intr.params[3]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
            K = np.array([
                [focal_length_x, 0, intr.params[4]],
                [0, focal_length_y, intr.params[5]],
                [3],
            ])
        elif intr.model=="SIMPLE_RADIAL":
            focal_length_x = intr.params
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
            K = np.array([
                [focal_length_x, 0, intr.params[3]],
                [0, focal_length_x, intr.params[4]],
                [3],
            ])
        else:
            assert False, "지원되지 않는 카메라 모델입니다. PINHOLE 또는 SIMPLE_PINHOLE만 사용하세요." [6]

        image_path = os.path.join(images_folder, os.path.basename(extr.name))
        image_name = os.path.basename(image_path).split(".")
        image = Image.open(image_path.replace('.JPG', '.jpg')) # 확장자 대문자 대응 [7]

        # 실제 이미지 크기에 맞춰 K 행렬 스케일 조정
        real_im_scale = image.size / width
        K[:2] *= real_im_scale

        cam_info = CameraInfo(uid=uid, R=R, T=T, K=K, FovY=FovY, FovX=FovX, image=image,
                              image_path=image_path, image_name=image_name, width=width, height=height)
        cam_infos.append(cam_info)
    sys.stdout.write('\n')
    return cam_infos




def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    
    # [DR 수정] PLY 파일에서 refl 속성이 있는지 확인하고 로드
    # 없을 경우 기본값(0.001)으로 초기화 [4]
    if 'refl' in vertices:
        refl = np.asarray(vertices['refl'])[..., np.newaxis]
    else:
        refl = np.ones((positions.shape[0], 1)) * 0.001

    try:
        colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
        normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    except:
        print('[Info] Load Ply color and normals failed, random init')
        colors = np.random.rand(*positions.shape) / 255.0
        normals = np.random.rand(*positions.shape)
        normals = normals / np.linalg.norm(normals, axis=-1, keepdim=True)

    return BasicPointCloud(points=positions, colors=colors, normals=normals, refl=refl)

def storePly(path, xyz, rgb, refl=None):
    # [DR 수정] 저장 규격(dtype)에 refl 필드 추가
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
             ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
             ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
             ('refl', 'f4')]

    normals = np.zeros_like(xyz)
    
    # 1. refl 정보가 없으면 기본값으로 생성 (N, 1) 형태로 확실히 지정
    if refl is None:
        refl = np.ones((xyz.shape[0], 1), dtype=np.float32) * 0.001

    # 2. 모든 데이터를 가로로 합침 (N, 10) 형태가 됨
    # x,y,z(3) + nx,ny,nz(3) + r,g,b(3) + refl(1) = 총 10개 컬럼
    attributes = np.concatenate((xyz, normals, rgb, refl), axis=1)

    # 3. [중요] elements 생성 시 데이터 개수(N)만큼만 할당해야 합니다.
    # xyz.shape 대신 xyz.shape[0]을 사용하세요.
    elements = np.empty(xyz.shape[0], dtype=dtype) 
    elements[:] = list(map(tuple, attributes))

    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)



def readColmapSceneInfo(path, images, eval, llffhold=8):
    try:
        # 1. 카메라 외상수/내상수 파일 로드 (바이너리 우선)
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.bin")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.bin")
        cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
    except:
        # 바이너리 실패 시 텍스트 파일 시도
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.txt")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.txt")
        cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

    reading_dir = "images" if images == None else images
    
    # 2. 모든 카메라 정보를 읽어옵니다. [2]
    cam_infos_unsorted = readColmapCameras(cam_extrinsics=cam_extrinsics, 
                                           cam_intrinsics=cam_intrinsics, 
                                           images_folder=os.path.join(path, reading_dir))
    
    # 3. 이미지 이름 순으로 정렬 [3]
    cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)

    # 4. 학습용(train) 및 테스트용(test) 카메라 분리 [3]
    if eval:
        train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]
        test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []

    # 5. 장면 정규화 값 계산 (KeyError: 'radius' 방지의 핵심) [3]
    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "sparse/0/points3D.ply")
    bin_path = os.path.join(path, "sparse/0/points3D.bin")
    txt_path = os.path.join(path, "sparse/0/points3D.txt")

    # 6. PLY 파일이 없을 경우 생성 로직 [4]
    if not os.path.exists(ply_path):
        print("Converting point3d.bin to .ply, will happen only the first time you open the scene.")
        try:
            xyz, rgb, _ = read_points3D_binary(bin_path)
        except:
            xyz, rgb, _ = read_points3D_text(txt_path)
        storePly(ply_path, xyz, rgb)

    # 7. 포인트 클라우드 로드 [4]
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    # 8. [중요] 모든 실제 데이터를 SceneInfo에 담아 반환 [1]
    return SceneInfo(
        point_cloud=pcd,
        train_cameras=train_cam_infos,
        test_cameras=test_cam_infos,
        nerf_normalization=nerf_normalization,
        ply_path=ply_path
    )


def readCamerasFromTransforms(path, transformsfile, depths_folder, white_background, is_test, extension=".png"):
    cam_infos = []
    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)
        fovx = contents["camera_angle_x"]
        frames = contents["frames"]

        for idx, frame in enumerate(frames):
            cam_name = os.path.join(path, frame["file_path"] + extension)
            c2w = np.array(frame["transform_matrix"])
            c2w[:3, 1:3] *= -1
            w2c = np.linalg.inv(c2w)
            R = np.transpose(w2c[:3,:3])
            T = w2c[:3, 3]

            image_path = os.path.join(path, cam_name)
            image_name = Path(cam_name).stem
            image = Image.open(image_path)
            
            im_data = np.array(image.convert("RGBA"))
            bg = np.array([1,1,1]) if white_background else np.array([0, 0, 0]) #bg = np.array([3]) if white_background else np.array()
            norm_data = im_data / 255.0
            arr = norm_data[:,:,:3] * norm_data[:, :, 3:4] + bg * (1 - norm_data[:, :, 3:4])
            image = Image.fromarray(np.array(arr*255.0, dtype=np.byte), "RGB")

            # [중요] 내상수 행렬(K) 정의 - 이 부분이 누락되어 NameError가 발생했습니다.
            fo = fov2focal(fovx, image.size[0])
            W, H = image.size[0], image.size[1]
            K = np.array([
                [fo, 0, W/2],
                [0, fo, H/2],
                [0,0,1],
            ])



            fovy = focal2fov(fov2focal(fovx, image.size[0]), image.size[1])
            
            # 깊이 맵 경로 설정 (Deferred Reflection 깊이 정규화용)
            depth_path = os.path.join(depths_folder, f"{image_name}.png") if depths_folder != "" else ""

            cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FovY=fovy, FovX=fovx, K=K, image=image,
                                      image_path=image_path, image_name=image_name, 
                                      width=image.size[0], height=image.size[1],
                                      depth_path=depth_path, depth_params=None, is_test=is_test))
    return cam_infos








def readRefNeRFSceneInfo(path, white_background, eval):
    import pickle
    
    pkl_files = [f for f in os.listdir(path) if f.endswith('.pkl')]
    if not pkl_files:
        assert False, f"No .pkl file found in {path}"
    
    pkl_path = os.path.join(path, pkl_files[0])
    with open(pkl_path, 'rb') as f:
        # pkl 파일을 로드합니다.
        data = pickle.load(f)

    train_cam_infos = []
    test_cam_infos = []

    # pkl 데이터가 리스트인지 딕셔너리인지 판단
    frames = data if isinstance(data, list) else data.get('frames', [])
    
    # 폴더 내의 모든 이미지 파일을 정렬해서 가져옵니다.
    all_images = sorted([f for f in os.listdir(path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

    for idx, frame in enumerate(frames):
        # 1. 행렬 추출
        if isinstance(frame, dict):
            c2w = np.array(frame['transform_matrix'])
            rel_path = frame.get('file_path', all_images[idx] if idx < len(all_images) else f"{idx:03d}.png")
        else:
            c2w = np.array(frame) # pkl 자체가 행렬 리스트인 경우
            rel_path = all_images[idx] if idx < len(all_images) else f"{idx:03d}.png"

        # 2. [핵심] 3x4 행렬을 4x4로 변환
        if c2w.shape == (3, 4):
            last_row = np.array([[0, 0, 0, 1]])
            c2w = np.concatenate([c2w, last_row], axis=0)
        
        # 3. 좌표계 변환 및 역행렬 계산
        c2w[:3, 1:3] *= -1 # NeRF(OpenGL) -> 3DGS 좌표계
        w2c = np.linalg.inv(c2w)
        R = np.transpose(w2c[:3,:3])
        T = w2c[:3, 3]

        # 4. 이미지 로드
        image_path = os.path.join(path, os.path.basename(rel_path))
        if not os.path.exists(image_path):
            image_path = os.path.join(path, all_images[idx])
        
        image = Image.open(image_path)
        
        # 5. 카메라 파라미터 설정
        fovx = 0.8 # 기본값 (약 45도)
        if isinstance(data, dict): fovx = data.get('camera_angle_x', 0.8)
        
        width, height = image.size
        focal = fov2focal(fovx, width)
        fovy = focal2fov(focal, height)
        
        K = np.array([[focal, 0, width/2], [0, focal, height/2], [0, 0, 1]])

        # 테스트 세트 분리 (8개당 1개)
        is_test = (idx % 8 == 0) if eval else False

        cam_info = CameraInfo(
            uid=idx, R=R, T=T, K=K, FovY=fovy, FovX=fovx, 
            image=image, image_path=image_path, image_name=Path(image_path).stem,
            width=width, height=height, 
            depth_params=None, depth_path="", is_test=is_test
        )

        if is_test:
            test_cam_infos.append(cam_info)
        else:
            train_cam_infos.append(cam_info)

    # 6. 장면 정규화 및 초기 포인트 생성
    nerf_normalization = getNerfppNorm(train_cam_infos)
    ply_path = os.path.join(path, "points3d.ply")
    if not os.path.exists(ply_path):
        print("Creating initial random points...")
        xyz = np.random.random((100000, 3)) * 2.6 - 1.3
        rgb = np.random.random((100000, 3)) * 255
        storePly(ply_path, xyz, rgb)

    pcd = fetchPly(ply_path)

    return SceneInfo(
        point_cloud=pcd, train_cameras=train_cam_infos, test_cameras=test_cam_infos,
        nerf_normalization=nerf_normalization, ply_path=ply_path, is_nerf_synthetic=True
    )




def readNerfSyntheticInfo(path, white_background, depths, eval, extension=".png"):
    # 1. 깊이 맵 폴더 경로 설정 (Deferred Reflection 깊이 정규화용) [3]
    depths_folder = os.path.join(path, depths) if depths != "" else ""

    # 2. 학습용 카메라 정보 로드 [3]
    # is_test=False를 전달하여 학습용임을 명시 (이전 TypeError 해결의 핵심)
    print("Reading Training Transforms")
    train_cam_infos = readCamerasFromTransforms(path, "transforms_train.json", depths_folder, white_background, False, extension)
    
    # 3. 테스트용 카메라 정보 로드 [3]
    # is_test=True를 전달하여 테스트용임을 명시
    print("Reading Test Transforms")
    test_cam_infos = readCamerasFromTransforms(path, "transforms_test.json", depths_folder, white_background, True, extension)
    
    # 4. eval 옵션이 False인 경우 모든 카메라를 학습용으로 통합 [1, 4]
    if not eval:
        train_cam_infos.extend(test_cam_infos)
        test_cam_infos = []

    # 5. 장면 정규화 값(radius, translate) 계산 [1, 4]
    # 이 작업이 누락되면 KeyError: 'radius'가 발생합니다.
    nerf_normalization = getNerfppNorm(train_cam_infos)

    # 6. 초기 포인트 클라우드(PLY) 처리 로직 [1, 4]
    ply_path = os.path.join(path, "points3d.ply")
    if not os.path.exists(ply_path):
        # NeRF Synthetic 데이터셋은 SfM 포인트가 없으므로 랜덤 포인트로 초기화
        num_pts = 100_000
        print(f"Generating random point cloud ({num_pts} points)...")
        xyz = np.random.random((num_pts, 3)) * 2.6 - 1.3
        shs = np.random.random((num_pts, 3)) / 255.0
        
        # 가우시안 모델 생성을 위한 기본 포인트 클라우드 객체 준비
        from utils.sh_utils import SH2RGB
        # [DR 수정] 생성된 포인트들을 PLY 파일로 저장 (법선은 0으로 초기화)
        storePly(ply_path, xyz, SH2RGB(shs) * 255)

    # 7. 생성되거나 기존에 존재하던 PLY 파일 로드 [2, 4]
    try:
        pcd = fetchPly(ply_path)
    except:
        print("Load Ply color and normals failed, random init")
        pcd = None

    # 8. 모든 정보를 담아 SceneInfo 객체 반환 [2, 4]
    return SceneInfo(
        point_cloud=pcd,
        train_cameras=train_cam_infos,
        test_cameras=test_cam_infos,
        nerf_normalization=nerf_normalization,
        ply_path=ply_path,
        is_nerf_synthetic=True
    )

sceneLoadTypeCallbacks = {
    "Colmap": readColmapSceneInfo,
    "Blender" : readNerfSyntheticInfo,
    "RefNeRF": readRefNeRFSceneInfo  # 이 줄이 있는지 확인!
    }