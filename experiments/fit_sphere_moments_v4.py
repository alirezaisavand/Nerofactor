"""V4 matched width-128 CPU fits with inherited V3 optimization and scoring."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
from time import monotonic
from unittest.mock import patch

import numpy as np
import scipy
import torch

from experiments import fit_sphere_moments_v3 as v3
from infrastructure.signatures import require
from scientific_variants import sphere_conditioned_moments as model

BASE = '7698b9aca96544c69985c06b4e48020ee8a69d33'
ROOT = v3.ROOT
ARCHIVE_MANIFEST = ROOT/'docs/results/anisotropic_geometry/dual-moment-fit-v3/artifact-manifest.json'


def authenticate():
    parent=json.loads(v3.v2.FREEZE.read_text())
    require(all(v3.v2.v1.digest(ROOT/k)==v for k,v in parent['source'].items()),'Inherited source differs')
    require(all(v3.v2.v1.digest(Path(k))==v for k,v in parent['external'].items()),'Timing sources differ')
    require(all(v3.v2.v1.digest(v3.v2.scalar.ANCHOR_ROOT/k)==v for k,v in parent['anchor'].items()),'Scalar anchor differs')
    require(parent['runtime']==dict(python=platform.python_version(),torch=torch.__version__,
            numpy=np.__version__,scipy=scipy.__version__),'Numerical packages differ')
    v3.v2.audit_inputs()
    manifest=json.loads(ARCHIVE_MANIFEST.read_text())
    root=Path(manifest['output'])
    for phase in ('teacher','width128'):
        record=manifest['phases'][phase]
        require(record['exit_code']==0,'V3 phase did not complete')
        for name in ('configuration.json','receipt.json')+(('targets.npz',) if phase=='teacher' else ()):
            p=root/phase/name
            ident=record['artifacts'][name]
            require(p.stat().st_size==ident['bytes'] and v3.v2.v1.digest(p)==ident['sha256'],'V3 artifact differs')
    original=v3.v2.numeric(v3.v2.ARCHIVE/'training-targets.npz')
    supplement=v3.v2.numeric(root/'teacher/targets.npz')
    dev=v3.v2.numeric(v3.v2.ARCHIVE/'held-evidence.npz')['held_cells']
    reserve=v3.v2.reserve_identity(original['cells'],dev)
    require(reserve==parent['final_reservation']==manifest['reservation'],'Reservation differs')
    require(not (set(map(tuple,supplement['cells'])) & (set(map(tuple,dev)) |
            set(map(tuple,v3.v2.reserved_cells(original['cells'],dev))))),'V3 target uses held cells')
    require(len(supplement['values'])==2048 and supplement['axes'].shape==(5,2048),'V3 teacher extent differs')
    return root,original,supplement,parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant',choices=('gram','first_order'))
    parser.add_argument('output',type=Path)
    parser.add_argument('--anchor-output',type=Path)
    parser.add_argument('--decision',type=Path)
    a=parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))==4,'Expected four CPU cores')
    require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==BASE,'Unexpected V4 base')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    root,original,supplement,parent=authenticate()
    cfg=dict(base=BASE,variant=a.variant,output=str(a.output),ridge=model.RIDGE,width=128,
        sources={str(p.relative_to(ROOT)):v3.v2.v1.digest(p) for p in
                 (Path(__file__).resolve(),Path(model.__file__).resolve(),v3.SOURCE)},
        inherited_freeze_sha256=v3.v2.v1.digest(v3.v2.FREEZE),
        v3_manifest_sha256=v3.v2.v1.digest(ARCHIVE_MANIFEST),
        v3_teacher_sha256=v3.v2.v1.digest(root/'teacher/targets.npz'),
        controls=v3.WORK,mix=[32,32],reserved=parent['final_reservation'],teacher_directions_in_fit=0)
    if a.variant=='first_order':
        from experiments import prepare_sphere_differential_anchor as prep
        from scientific_variants import sphere_differential_moments as differential

        require(a.decision.is_file(),'First-order fit needs a recorded V4 development decision')
        table,identity=prep.load_verified(a.anchor_output)
        cfg.update(first_order=identity,decision_sha256=v3.v2.v1.digest(a.decision),
                   first_order_implementation=v3.v2.v1.digest(Path(differential.__file__)))
        base_anchor=v3.v2.model.ScalarAnchor
        anchor=lambda **kwargs: differential.CombinedAnchor(base_anchor(**kwargs),base_anchor(**table))
        run=patch.multiple(v3.v2.model,AnchoredMoments=differential.DifferentialMoments,ScalarAnchor=anchor)
    else:
        run=patch.object(v3.v2.model,'AnchoredMoments',model.ConditionedMoments)
    a.output.mkdir()
    v3.v2.v1.write(a.output/'configuration.json',cfg)
    start=monotonic()
    try:
        with run:
            v3.fit(128,a.output,original,supplement)
    except BaseException as exc:
        v3.v2.v1.write(a.output/'failure.json',dict(error=repr(exc),seconds=monotonic()-start))
        raise


if __name__=='__main__':
    main()
