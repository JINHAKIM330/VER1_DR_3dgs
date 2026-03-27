# arguments/__init__.py

from argparse import ArgumentParser, Namespace
import sys
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                elif t == list:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, nargs="+")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                elif t == list:
                    group.add_argument("--" + key, default=value, nargs="+")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        # arg_name(키)과 arg_value(값)로 분리해서 받습니다.
        for arg_name, arg_value in vars(args).items():
            # self(클래스 인스턴스)에 해당 속성이 있는지 확인
            if arg_name in vars(self) or ("_" + arg_name) in vars(self):
                # group 객체에 실제 값(arg_value)을 할당합니다.
                setattr(group, arg_name, arg_value)
        return group

class ModelParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._resolution = -1
        self._white_background = False
        self.data_device = "cuda"
        self.eval = False
        # [에러 해결] depths 속성 추가 (기본값은 빈 문자열)
        self.depths = "" 
         # [추가] 카메라 로딩 및 노출 제어 관련 속성
        self.depths = ""            # 깊이 맵 경로
        self.train_test_exp = False  # 노출(Exposure) 최적화 여부
        super().__init__(parser, "Loading Parameters", sentinel)
        

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 30_000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        
        # --- Reflection Specific Parameters ---
        self.refl_lr = 0.006                   # 반사율 학습률 [1]
        self.envmap_cubemap_lr = 0.05          # 환경 맵 학습률 [2]
        self.refl_init_value = 1e-3            # 반사율 초기값 [2]
        self.lambda_refl_smooth = 0.4          # 반사 평활화 가중치 [2]
        self.init_until_iter = 3000            # 부트스트랩(반사 미학습) 종료 시점 [2]
        self.normal_prop_until_iter = 24_000   # 법선 전파 종료 시점 [2]
        # --------------------------------------

        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        self.densification_interval = 100
        self.opacity_reset_interval = 3000
        self.densify_from_iter = 500
        self.densify_until_iter = 30_000
        self.densify_grad_threshold = 0.0002
        self.prune_opacity_threshold = 0.005
        self.feature_rest_from_iter = 10_000
        
        # Normal Propagation을 위한 추가 제어 변수들 [3]
        self.opac_lr0_interval = 200
        self.densification_interval_when_prop = 500
        self.longer_prop_iter = 0
        self.use_env_scope = False
        self.env_scope_center = [0., 0., 0.]
        self.env_scope_radius = 0.0




        ##추가된 것들###
        # [추가] 깊이 정규화 관련 하이퍼파라미터
        self.depth_l1_weight_init = 1.0  # 초기 깊이 손실 가중치
        self.depth_l1_weight_final = 0.01 # 최종 깊이 손실 가중치
        self.random_background = False

        super().__init__(parser, "Optimization Parameters")

def get_combined_args(parser : ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found")
        pass
    
    args_cfgfile = eval(cfgfile_string)
    merged_dict = vars(args_cfgfile).copy()
    for k,v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)