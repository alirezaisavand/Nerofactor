"""Single native validation render per case, with read-only stack-frame capture."""
import argparse
from contextlib import nullcontext
import inspect
import os
from pathlib import Path
import resource
import shutil
import sys
import time
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_volume_gate24 as b
from benchmarks.generate_bell_e11 import run_with_cleanup
from experiments.bell_geometry_gate11_evaluate import camera_prefix_cpu, cuda_factories, ray_error
from experiments.bell_geometry_gate10_train_v1 import own_checkpoint, state_sha
from experiments.donut_reconstructed_geometry_v1 import save
from experiments.evaluate_bell_tensor_appearance_gate24 import numeric
from infrastructure.g_checkpoint import strict_network_load
from infrastructure.stage_sources import PINS, activate, imported_sources

CORE=('z_vals','mid_z_vals','dists','points','inner_mask','alpha','alpha_inner','alpha_outer',
      'weights','weights_inner','weights_outer','sampled_color','sampled_inner','sampled_outer')
VALIDATION=('depth','points','gradients','inner_mask')
OUTPUTS=('ray_rgb','fg_rgb','bg_rgb','fg_acc','acc','normal','depth')
# test_step drops raw render fields such as metallic and roughness before exporting.
EXPORT_KEYS=('ray_rgb','normal','diffuse_albedo','diffuse_light','diffuse_color','specular_albedo',
             'specular_light','specular_color','specular_ref','occ_prob','indirect_light','fg_rgb','bg_rgb','fg_acc')


def checked_rays(values, reference, pixels):
    error=ray_error(values,reference['origins'][pixels],reference['directions'][pixels])
    b.require(max(error.values())<=2e-6,'Native validation camera rays differ')
    return error


def exporter_layout(metrics,torch):
    """Trace channel placement through the original exporter using artificial marker tiles."""
    fake={k:torch.zeros((32,32,3),device='cpu') for k in EXPORT_KEYS}
    fake['gt_rgb']=torch.zeros_like(fake['ray_rgb'])
    fake['normal'].fill_(.25)
    fake['fg_acc'].fill_(.75)
    images=[]
    with patch.object(metrics,'Path',return_value=MockOutput()), patch.object(metrics,'imsave',side_effect=lambda _,a:images.append(a)), \
            patch.object(metrics,'compute_psnr',return_value=0.), patch.object(metrics,'structural_similarity',return_value=1.):
        metrics.ShapeRenderMetrics({})(fake,{},0,data_index=0,model_name='layout-witness')
    b.require(len(images)==1 and images[0].shape==(160,128,3),'Unexpected native exporter layout')
    tiles=images[0][16::32,16::32,0]
    positions={}
    for name,level in (('normal',63),('fg_acc',191)):
        found=np.argwhere(tiles==level)
        b.require(found.shape==(1,2),'Cannot localize exporter marker '+name)
        positions[name]=found[0].tolist()
    return positions


class MockOutput:
    def mkdir(self, **_):
        pass

    def __str__(self):
        return '<in-memory layout witness>'


class Capture:
    def __init__(self, torch, field, renderer, network, case, caps):
        self.net=network
        self.case=case
        self.caps=caps
        self.array={}
        self.phase='load'
        self.work=dict.fromkeys(caps,0)
        self.codes=dict(load=torch.load.__code__, render=renderer.NeROShapeRenderer.render.__code__,
                        core=renderer.NeROShapeRenderer.render_core.__code__,
                        sdf=field.SDFNetwork.forward.__code__, gradient=field.SDFNetwork.gradient.__code__,
                        sdf_alpha=renderer.NeROShapeRenderer.compute_sdf_alpha.__code__,
                        density=renderer.NeROShapeRenderer.compute_density_alpha.__code__,
                        validation=renderer.NeROShapeRenderer.compute_validation_info.__code__,
                        appearance=network.color_network.forward.__code__)
        self.forbidden={inspect.unwrap(fn).__code__ for fn in (torch.save,torch.Tensor.backward,
                       torch.optim.Optimizer.__init__,torch.optim.Adam.step,torch.optim.Optimizer.load_state_dict,
                       field.extract_geometry)}

    def charge(self,key,n):
        self.work[key]+=n
        b.require(self.work[key]<=self.caps[key],f'Exceeded {key} budget')

    def store(self,prefix,keys,values):
        for name in keys:
            key=prefix+name
            b.require(key not in self.array,'Duplicate capture '+key)
            self.array[key]=values[name].detach().cpu().numpy().copy()

    def validation_sdf(self,frame):
        parent=frame.f_back
        while parent is not None:
            if parent.f_code==self.codes['validation']:
                return True
            # The direct validation query passes through nn.Module. The reflection
            # and gradient queries pass through other source functions.
            if not parent.f_code.co_filename.endswith('/torch/nn/modules/module.py'):
                return False
            parent=parent.f_back
        return False

    def observe(self,frame,event,result):
        code=frame.f_code
        if event=='call':
            b.require(code not in self.forbidden,'Forbidden operation reached')
            if code==self.codes['load']:
                b.require(self.phase=='load' and frame.f_locals.get('map_location')=='cpu','Expected one CPU checkpoint load')
                self.charge('checkpoint_loads',1)
            if code==self.codes['render']:
                r=frame.f_locals
                b.require(self.phase=='render' and r['self'] is self.net and not self.net.training and
                          r['perturb_overwrite']==r['cos_anneal_ratio']==0 and r['is_nerf'] is False and
                          r['is_train'] is False and r['step']==self.case['step']-1,'Not pinned native validation')
                self.charge('renders',1)
                self.charge('rays',len(r['rays_d']))
            if code==self.codes['core']:
                self.charge('sample_slots',frame.f_locals['z_vals'].numel())
            for name,arg,key in [('sdf','inputs','sdf_forwards'),('gradient','x','sdf_gradients'),
                                 ('appearance','points','shaded_points')]:
                if code==self.codes[name]:
                    b.require(self.phase in ('render','diagnostics'),'Unapproved model query')
                    self.charge(key,frame.f_locals[arg].numel()//3)
        if event!='return' or result is None or self.phase!='render':
            return
        if code==self.codes['core']:
            self.store('',CORE,frame.f_locals)
        elif code==self.codes['validation']:
            self.store('validation_',VALIDATION,frame.f_locals)
        elif code==self.codes['sdf_alpha']:
            _,gradient,_,inv_s,sdf=result
            self.store('inner_',('gradient','inv_s','sdf'),dict(gradient=gradient,inv_s=inv_s,sdf=sdf))
        elif code==self.codes['density']:
            self.store('outer_',('density',),frame.f_locals)
        elif code==self.codes['sdf'] and self.validation_sdf(frame):
            self.store('validation_',('sdf',),dict(sdf=result[...,0]))

    def __enter__(self):
        b.require(sys.getprofile() is None,'Fresh capture profiler required')
        sys.setprofile(self.observe)
        return self

    def __exit__(self,*args):
        sys.setprofile(None)


def native(f,args):
    import torch
    import torch.utils.cpp_extension
    import yaml
    from experiments.bell_geometry_gate24 import selected_appearance
    from infrastructure.geometry_training_smoke import runtime_identity

    case=f['cases'][args.case]
    paths={k:b.check(Path('/inputs')/k, identity) for k,identity in case['inputs'].items()}
    out=Path('/outputs')
    b.require(os.getuid()!=0 and torch.__version__=='1.8.1+cu111' and torch.version.cuda=='11.1' and
              sys.version_info[:2]==(3,8) and torch.cuda.device_count()==1 and
              torch.cuda.get_device_name(0)=='NVIDIA A100 80GB PCIe' and
              all(os.statvfs(p).f_flag&os.ST_RDONLY for p in
                  (Path('/'),b.ROOT,Path('/inputs/jit'),Path('/authorization.json'),*paths.values())) and
              not set(p.name for p in out.iterdir())-{'console.txt','container.cid'} and
              os.environ.get('TORCH_EXTENSIONS_DIR')==str(out/'torch_extensions'),
              'Unexpected isolated diagnostic runtime')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    torch.cuda.set_per_process_memory_fraction(.25)
    rt=runtime_identity(torch)
    b.require(all(rt[k]==case['arithmetic'][k] for k in case['arithmetic']),'Native arithmetic changed')
    source,_=activate('geometry',PINS['geometry'])
    before=time.monotonic()
    record=dict(protocol=b.PROTOCOL,case=args.case,commit=args.commit,freeze_sha256=args.freeze_sha256,
                authorization_sha256=args.authorization_sha256,status='started',runtime=rt,inputs=case['inputs'])
    receipt=out/'receipt.json'
    b.write(receipt,record)

    def work():
        for name,identity in f['jit_cache'].items():
            cache=b.check(Path('/inputs/jit')/name,identity)
            dst=out/'torch_extensions'/name
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(cache,dst)
        plugin_identity=f['jit_cache']['nvdiffrast_plugin/nvdiffrast_plugin.so']
        (out/'assets').symlink_to(source/'assets',target_is_directory=True)
        os.chdir(out)
        from nvdiffrast.torch import ops
        from network import field,metrics,renderer
        plugin=ops._get_plugin()
        b.require(b.item(Path(plugin.__file__))==plugin_identity,'JIT runtime changed')
        cfg=yaml.safe_load((b.ROOT/f['cfg']).read_text())
        with selected_appearance() if case['tensor'] else nullcontext():
            net=renderer.NeROShapeRenderer(cfg,training=False)
            b.require(not net.is_nerf and net.cfg['downsample_ratio']==.25 and net.cfg['test_downsample_ratio'] and
                      net.cfg['test_ray_num']==512 and not net.cfg['val_geometry'] and
                      not net.color_network.cfg['human_light'],'Native Bell validation config differs')
            capture=Capture(torch,field,renderer,net,case,f['per_case_limits'])
            with capture:
                _,state=own_checkpoint(paths['model.pth'],case['step'],net,torch,expected=case['inputs']['model.pth'])
                strict_network_load(net,state['network_state_dict'],torch)
                del state
                net.eval().cuda()
                initial=state_sha(net.state_dict())
                b.require(initial==case['network_sha256'],'Restored network bytes differ from accepted evaluation')
                cal=numeric(paths['calibration.npz'])
                ref=numeric(paths['rays.npz'])
                b.require(cal['source_camera_ids'][58]==58,'Unexpected camera calibration index')
                pixels=np.asarray(case['pixels'],np.int64)
                info=dict(imgs=torch.zeros((1,3,128,128),device='cpu'),
                          Ks=torch.from_numpy(cal['K'][58])[None],poses=torch.from_numpy(cal['pose'][58])[None])
                with torch.no_grad():
                    info=renderer.imgs_info_downsample(info,.25)
                    values,batch,poses=camera_prefix_cpu(net,info,pixels,torch)
                    record['cpu_ray_error']=checked_rays(values,ref,pixels)
                    with cuda_factories(torch):
                        values=net._process_ray_batch({k:v.cuda() for k,v in batch.items()},poses.float().cuda())
                        record['native_ray_error']=checked_rays(values,ref,pixels)
                        capture.phase='render'
                        output=net.render(*values,0,0,is_train=False,step=case['step']-1,is_nerf=False)
                    capture.store('native_',OUTPUTS,output)
                    from experiments.report_bell_volume_gate24 import depth_mechanisms
                    a=capture.array
                    a['pixels']=pixels
                    a['origins'],a['directions']=[x.cpu().numpy().copy() for x in values[:2]]
                    a['mesh_depth']=ref[case['mesh_prefix']+'_depth'][pixels]
                    a['mesh_normal']=ref[case['mesh_prefix']+'_normal'][pixels]
                    a['oracle_hit']=ref['oracle_hit'].ravel()[pixels]
                    replay=depth_mechanisms(a)
                    capture.phase='diagnostics'
                    for name in ('independent_inner_depth','dominant_midpoint'):
                        defined=np.isfinite(replay[name])
                        if name=='dominant_midpoint':
                            xyz=a['points'][defined,replay['peak_index'][defined]]
                        else:
                            xyz=a['origins'][defined]+a['directions'][defined]*replay[name][defined,None].astype(np.float32)
                        x=torch.from_numpy(xyz).cuda()
                        sdf=np.full(len(pixels),np.nan,np.float32)
                        gradient=np.full((len(pixels),3),np.nan,np.float32)
                        if len(x):
                            sdf[defined]=net.sdf_network.sdf(x).detach().cpu().numpy().ravel()
                            gradient[defined]=net.sdf_network.gradient(x).detach().cpu().numpy()
                        positions=np.full((len(pixels),3),np.nan,np.float32)
                        positions[defined]=xyz
                        a[name+'_positions']=positions
                        a[name+'_sdf']=sdf;a[name+'_gradient']=gradient
                b.require(state_sha(net.state_dict())==initial and all(p.grad is None for p in net.parameters()),
                          'Diagnostic changed the restored state')
            record['work']=capture.work
            b.require(record['work']['rays']==len(pixels) and record['work']['checkpoint_loads']==1 and
                      record['work']['renders']==1 and record['work']['sample_slots']==160*len(pixels),
                      'Unexpected native workload')
            b.require(set(EXPORT_KEYS)<=set(output),'Missing validation exporter fields')
            record['exporter_layout']=exporter_layout(metrics,torch)
            b.require(all(record['exporter_layout'][k]==f['layout'][k] for k in ('normal','fg_acc')),
                      'Native exporter placement differs')
            save(out/'capture.npz',a)
            record['capture']=b.item(out/'capture.npz')
            record['network_sha256']=initial
            record['plugin']=b.item(Path(plugin.__file__))
            b.require(record['plugin']==plugin_identity,'JIT runtime changed during capture')
            record['imported_sources']=imported_sources(source)

    try:
        run_with_cleanup(work,torch)
        b.require(sys.getprofile() is None and torch.tensor(0.).device.type=='cpu','Cleanup incomplete')
        record.update(status='complete',cleanup_verified=True)
    except BaseException as exc:
        record.update(status='failed',error=str(exc))
        raise
    finally:
        record.update(wall_seconds=time.monotonic()-before,max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        temp=receipt.with_suffix('.next')
        b.write(temp,record);temp.replace(receipt)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=('preflight','case-settings','native','verify'))
    ap.add_argument('--case',choices=b.CASES)
    ap.add_argument('--authorization',type=Path)
    for key in ('commit','freeze-sha256','authorization-sha256'):
        ap.add_argument('--'+key,required=True)
    args=ap.parse_args()
    f=b.plan(args.freeze_sha256)
    out=Path(f['output'])
    auth=Path('/authorization.json') if args.phase=='native' else args.authorization or out/'authorization.json'
    b.approval(f,args,auth)
    if args.phase=='native':
        native(f,args)
    elif args.phase=='verify':
        b.require(auth.parent==out,'Verification must use the frozen output directory')
        from experiments.report_bell_volume_gate24 import verify
        verify(f,args)
    elif args.phase=='case-settings':
        b.require(auth.parent==out and b.digest(out/'freeze.json')==args.freeze_sha256,
                  'Detached diagnostic launch evidence')
        print(f['image'])
        print(f['jit_cache_root'])
        for name in ('model.pth','calibration.npz','rays.npz'):
            print(f['cases'][args.case]['host_paths'][name])
    else:
        b.require(not os.path.lexists(out),'Fresh diagnostic output required')
        b.host_inputs(f)
        print(out)


if __name__=='__main__':
    main()
