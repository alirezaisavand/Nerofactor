"""CPU witness for the actual official shader binding and paired start."""
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.functional import normalize

from experiments import evaluate_learned_geometry_transfer as run
from experiments import bench_geometry_spd_gate28 as bench
from experiments.sphere_moment_fixture import OFFICIAL
from scientific_variants import sphere_native_learned_v2 as native


def main(out):
    torch.set_num_threads(4)
    anchor,_=run.ap.inputs()
    models,witness=run.load_models(anchor)
    theta={k:v.float().numpy() for k,v in models['V2'].map.state_dict().items()}
    scalar=run.ap.v2.numeric(run.ap.v2.scalar.ANCHOR_ROOT/'anchor.npz')
    rotation=run.ap.analytic.base.fixed_rotation()
    with patch.object(bench.c,'NATIVE',OFFICIAL),patch.object(np,'math',math,create=True):
        parent=bench.fixture_parent()
        net=[]
        expected=None
        for eta in (0,1):
            torch.manual_seed(6033)
            field=SimpleNamespace(AppShadingNetwork=parent)
            renderer=SimpleNamespace(AppShadingNetwork=parent)
            with native.bind(field,renderer,eta=eta,assets=(theta,scalar,rotation)):
                net.append(renderer.AppShadingNetwork({}))
            assert field.AppShadingNetwork is renderer.AppShadingNetwork is parent
            state=torch.get_rng_state()
            if expected is None:
                expected=state
            else:
                assert torch.equal(expected,state)
        torch.manual_seed(6033)
        parent({})
        assert torch.equal(torch.get_rng_state(),expected)
    assert all(torch.equal(x,net[1].state_dict()[k]) for k,x in net[0].state_dict().items())
    n=normalize(torch.randn(80,3)+torch.tensor([0.,0.,2.]),dim=1).requires_grad_()
    view=normalize(n.detach()+torch.randn_like(n)*.8,dim=1)
    point=torch.randn(80,3)*.2
    latent=torch.randn(80,256)*.1
    a,b=(m(point,n,view,latent,None,True)[0] for m in net)
    assert torch.equal(a,b)
    gradients=[torch.autograd.grad(y.square().mean(),(n,m.tensor)) for y,m in zip((a,b),net)]
    assert all(torch.isfinite(x).all() for g in gradients for x in g)
    trace=lambda g:g[:3].sum(0)
    assert torch.allclose(trace(gradients[0][1]),trace(gradients[1][1]),atol=1e-7,rtol=1e-5)
    opening=float((gradients[1][1]-gradients[0][1]).norm())
    assert opening>1e-6 and all(not p.requires_grad for m in net for p in m.physical.parameters())
    out.mkdir()
    np.savez(out/'fixed-rotation.npz',matrix=rotation)
    root=Path(run.ap.read(run.ap.V2_RESULTS)['output'])
    assets={'weights':root/'model.npz','scalar_anchor':run.ap.v2.scalar.ANCHOR_ROOT/'anchor.npz',
            'fixed_rotation':out/'fixed-rotation.npz'}
    record=dict(cpu_only=True,official_shader_cpu_fixture=True,paired_state_equal=True,initial_rgb_equal=True,
                rng_matches_parent=True,shared_trace_gradient_equal=True,anisotropic_gradient_opening=opening,
                encoder_replay=witness['V2'],assets={k:dict(path=str(v),sha256=run.ap.v2.v1.digest(v))
                                                   for k,v in assets.items()})
    (out/'receipt.json').write_text(json.dumps(record,indent=2,sort_keys=True)+'\n')
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    import sys
    main(Path(sys.argv[1]))
