"""Train two mask-free G arms and run their isolated geometry evaluations."""
import argparse
from contextlib import ExitStack, nullcontext
from pathlib import Path
from shutil import copyfile
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == '__mp_main__':
    from infrastructure.bell_geometry_workers_v2 import bootstrap_geometry_worker
    bootstrap_geometry_worker()

from benchmarks import bell_geometry_gate25 as b
from experiments import bell_geometry_gate11 as lifecycle, bell_geometry_gate24 as tensor
from experiments import bell_geometry_gate10_train_v1 as training
from scientific_variants import geometry_mask_free_v1 as mask_free

ACCESS = dict(train={k:122 for k in ('rgb','K','pose')}, validation={k:1 for k in ('rgb','K','pose')})
MASK_COUNTS = "r['mask_forward_calls']==g.STEP and r['mask_trace_rows']==15006"
bind = mask_free.bind_method


def stage(f, root):
    source = Path(f['gate22_root'])/'training'
    staged = root/'training-rgb'
    staged.mkdir()
    for name, identity in f['rgb_files'].items():
        dst = staged/name
        dst.parent.mkdir(parents=True, exist_ok=True)
        copyfile(b.check(source/name, identity), dst)
        b.check(dst, identity)
    training.g.read_staged(dict(f, train_files=f['training_rgb']), staged)
    for value in (root,f['image'],Path(f['acquisition'])/'geometry',f['outside_mask_path'],f['jit_cache_root']):
        print(value)


class RGBOnly(training.Acquisition):
    def access(self, key, camera):
        b.require(key in ('rgb','K','pose'), 'Silhouette/depth access in RGB-only worker')
        super().access(key, camera)


def train_runner(tensor_aware):
    changes = [
        ("report['data_access']==dict(train={k:122 for k in ('rgb','mask','K','pose')},\n"
         "                                           validation={**{k:1 for k in ('rgb','mask','K','pose')},'depth':300})",
         "report['data_access']==ACCESS"),
        ("        original_test=n.test_step",
         "        check_mask_free(n,t,report)\n        original_test=n.test_step"),
    ]
    if tensor_aware:
        changes += [
            ('initial_state_sha256=state_sha(n.state_dict())',
             "**initial_witness(n,t.optimizer,f['O0']['initial_state_sha256'])"),
            ("report['training_witnesses'].append(row)",
             "row['appearance_head'] = head_norms(t.network.color_network)\n                report['training_witnesses'].append(row)"),
        ]
    run = bind(training.run, changes, Acquisition=RGBOnly, ACCESS=ACCESS, check_mask_free=check_mask_free,
               initial_witness=tensor.initial_witness, head_norms=tensor.head_norms)
    def train(out, source, f, report, torch, cfg, budget, progress):
        b.check(Path('/inputs/training/calibrations.npz'), f['rgb_files']['calibrations.npz'])
        with tensor.selected_appearance() if tensor_aware else nullcontext():
            run(out, source, dict(f, train_files=f['training_rgb']), report, torch, mask_free.config(cfg), budget, progress)
    return train


def check_mask_free(network, trainer, report):
    b.require(set(network.train_batch)=={'dirs','rgbs','idxs'} and set(network.train_imgs_info)==
              set(network.test_imgs_info)=={'imgs','Ks','poses'} and not network.is_nerf and
              trainer.cfg['loss']==mask_free.config(report['original_configuration'])['loss'],
              'RGB-only ray, raster or objective dispatch differs')
    report['mask_free_training'] = dict(losses=trainer.cfg['loss'], raster_keys=sorted(network.train_imgs_info),
                                       ray_keys=sorted(network.train_batch), mask_files_mounted=False)


def completed_runner(tensor_aware):
    received = bind(lifecycle.completed_train, [(MASK_COUNTS, "r['mask_forward_calls']==r['mask_trace_rows']==0")])
    def completed(root, f, args):
        report = received(root, f, args)
        b.require(report['data_access']==ACCESS and report['mask_free_training']['mask_files_mounted'] is False and
                  'mask' not in report['mask_free_training']['losses'] and
                  (report.get('added_parameters',0)==1542)==tensor_aware, 'Unexpected mask-free training receipt')
        if tensor_aware:
            b.require(report['added_initial_tensors_zero'] and all('appearance_head' in x for x in report['training_witnesses']),
                      'Tensor initialization/trajectory receipt differs')
        return report
    return completed


def batch_approval(f, args, path):
    from subprocess import check_output
    b.require(path.resolve()==path and b.digest(path)==args.authorization_sha256 and
              b.read(path)==b.authorization(f,args.commit,args.freeze_sha256),'Exact Gate 25 approval required')
    if args.phase == 'preflight':
        head=check_output(['git','rev-parse','HEAD'],cwd=b.ROOT,text=True).strip()
        b.require(head==args.commit and not check_output(['git','status','--porcelain'],cwd=b.ROOT),
                  'Fresh batch must use the clean authorized commit')


def preflight(f):
    i = Path(f['batch_output'])
    b.require(not i.exists() and not i.is_symlink(), 'Fresh factorial output required')
    for name, identity in f['rgb_files'].items():
        b.check(Path(f['gate22_root'])/'training'/name, identity)
    for name, identity in f['eval_files'].items():
        b.check(Path(f['acquisition'])/'geometry'/name, identity)
    for name, identity in f['jit_cache'].items():
        b.check(Path(f['jit_cache_root'])/name,identity)
    for root, files in f['archives'].values():
        for name, identity in files.items():
            b.check(Path(root)/name,identity)
    b.check(Path(f['outside_mask_path']),f['outside_mask'])
    for c in f['splits']['held_view_nvs']:
        b.check(Path(f['reference_root'])/f'camera-{c}.npz', f['inventory'][c]['reference'])
        for key,suffix in [('prediction',''),('support','-support')]:
            b.check(Path(f['gate23_held'])/f'camera-{c}{suffix}.npz', f['historical_rgb'][c][key])
    from shutil import disk_usage
    b.require(disk_usage(i.parent).free>f['storage_bytes'], 'Insufficient batch evidence space')
    print(i)


def dispatch(f, args, arm):
    from experiments import evaluate_bell_geometry_gate25 as evaluate
    spec=b.arm_plan(f,arm)
    tensor_aware=arm=='25-B'
    completed=completed_runner(tensor_aware)
    with ExitStack() as stack:
        for k,v in dict(PROTOCOL=b.PROTOCOL, VARIANT=spec['variant'],
                        freeze=b.plan, authorization=b.authorization).items():
            stack.enter_context(patch.object(lifecycle.g,k,v))
        if args.phase in ('train','evaluate'):
            run=bind(lifecycle.native, [(MASK_COUNTS, "r['mask_forward_calls']==r['mask_trace_rows']==0")],
                completed_train=completed, training=SimpleNamespace(run=train_runner(tensor_aware)),
                evaluation=SimpleNamespace(run=evaluate.runner(tensor_aware)),
                select=lambda renderer, observer: mask_free.select(renderer,spec['variant']))
            run(spec,args)
        else:
            out=Path(spec['host_output'])
            for phase in ('train', 'evaluate'):
                b.require((out/f'{phase}-exit-code.txt').read_text().strip()=='0' and
                          (out/f'{phase}-container-absent.txt').read_text().strip()=='absent','Missing host completion')
            train=completed(out/'train',spec,args)
            evaluate.verify(spec,args,out,train)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('preflight','stage','train','evaluate','verify','report'))
    parser.add_argument('--arm', choices=b.ARMS)
    parser.add_argument('--authorization', type=Path)
    for name in ('commit','freeze-sha256','authorization-sha256'):
        parser.add_argument('--'+name, required=True)
    args=parser.parse_args()
    f=b.plan(args.freeze_sha256)
    root=Path(f['batch_output'])
    auth=Path('/authorization.json') if args.phase in ('train','evaluate') else args.authorization or root/'authorization.json'
    batch_approval(f,args,auth)
    if args.phase=='preflight':
        preflight(f)
    elif args.phase=='stage':
        stage(f,root)
    elif args.phase=='report':
        from experiments.report_bell_geometry_gate25 import report
        report(f,root,args)
    else:
        dispatch(f,args,args.arm)


if __name__ == '__main__':
    main()
