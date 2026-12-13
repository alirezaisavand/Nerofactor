"""Load the official inference graph from pinned local sources and numeric weights."""
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys
from unittest.mock import patch

from infrastructure.signatures import require


def custom_class(path,name):
    spec = spec_from_file_location(path.stem,path)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return getattr(module,name)


def predictor(f,torch):
    require(os.environ.get('HF_HUB_OFFLINE')=='1' and os.environ.get('XFORMERS_DISABLED')=='1'
            and torch.version.cuda==f['resources']['cuda_version'] and torch.cuda.is_available() and torch.cuda.device_count()==1
            and torch.cuda.get_device_name(0)=='NVIDIA A100 80GB PCIe','Detached GPU/offline settings')
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(f['resources']['cuda_allocator_fraction'],0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(f['inference']['seed'])
    root = Path(f['assets'])
    sys.path[:0] = [str(root/'StableNormal'),str(root/'dinov2')]
    from dinov2.hub.backbones import dinov2_vitl14
    from stablenormal.pipeline_stablenormal import StableNormalPipeline
    from stablenormal.pipeline_yoso_normal import YOSONormalsPipeline
    from stablenormal.scheduler.heuristics_ddimsampler import HEURI_DDIMScheduler

    full = root/'stable-normal-v0-1'
    yoso = root/'yoso-normal-v0-3'
    opts = dict(variant='fp16', torch_dtype=torch.float16, local_files_only=True, use_safetensors=True)
    normal_control = custom_class(full/'controlnet/controlnetvae.py','ControlNetVAEModel')
    dino_control = custom_class(full/'dino_controlnet/dino_controlnetvae.py','DINOControlNetVAEModel')

    def local_dino(repo,name):
        require((repo,name)==('facebookresearch/dinov2','dinov2_vitl14'),'Unexpected upstream dependency')
        state = torch.load(f['models']['dino']['path'],map_location='cpu',weights_only=True)
        require(isinstance(state,dict) and all(isinstance(k,str) and isinstance(x,torch.Tensor) for k,x in state.items()),
                'Unexpected DINO tensor format')
        dino = dinov2_vitl14(pretrained=False)
        dino.load_state_dict(state,strict=True)
        return dino

    start = YOSONormalsPipeline.from_pretrained(str(yoso),safety_checker=None,
        controlnet=normal_control.from_pretrained(str(yoso/'controlnet'),**opts),**opts).to('cuda:0')
    with patch.object(torch.hub,'load',local_dino):
        pipe = StableNormalPipeline.from_pretrained(str(full),safety_checker=None,
            scheduler=HEURI_DDIMScheduler(prediction_type='sample',beta_start=.00085,beta_end=.012,beta_schedule='scaled_linear'),
            controlnet=normal_control.from_pretrained(str(full/'controlnet'),**opts),
            dino_controlnet=dino_control.from_pretrained(str(full/'dino_controlnet'),**opts),**opts)
    pipe.x_start_pipeline = start
    pipe.to('cuda:0')
    pipe.prior.to('cuda:0',torch.float16)
    require(start.t_start==401 and start.default_denoising_steps==1,'Changed full-model YOSO settings')
    return pipe
