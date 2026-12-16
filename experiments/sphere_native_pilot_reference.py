"""Bounded CPU preparation of shared-nuisance reference derivatives from Gate 27."""
from hashlib import sha256
from pathlib import Path
from time import monotonic
import sys
from unittest.mock import patch

import numpy as np
import torch

from benchmarks import geometry_appearance_gate27 as g27
from benchmarks import sphere_native_pilot as pilot
from benchmarks.geometry_appearance_gate26 import Environment
from experiments.analyze_geometry_appearance_gate27 import projected_information
from experiments.geometry_appearance_gate26 import derivative
from experiments.train_geometry_appearance_gate27 import load_state
from infrastructure.signatures import require
from scientific_variants import sphere_anchored_moments as anchor
from scientific_variants.sphere_v2_real import NativeMoments
from scientific_variants.sphere_native_learned_v2 import read_assets
from scientific_variants.geometry_appearance_gate27 import SCALE, frame_and_view
from scientific_variants.geometry_spd_appearance_gate28 import reflectance

g = pilot.gate
FLOOR = 2e-5


def profile(total, target, geometry_jac, nuisance_jac):
    """Project the residual and geometry Jacobian in the local Charbonnier metric."""
    residual = total-target
    row_weight = ((residual**2).sum(-1)+.001)**(-.25)
    r = (residual*row_weight[:,None]).reshape(-1)
    j = (geometry_jac*row_weight[:,None,None]).reshape(len(r),-1)
    n = (nuisance_jac*row_weight[:,None,None]).reshape(len(r),-1)
    left, singular, _ = np.linalg.svd(n,full_matrices=False)
    basis = left[:,singular>=max(1e-8,1e-5*singular[0])]
    return dict(fixed=(j.T@r/len(total)).tolist(), profiled=(j.T@(r-basis@(basis.T@r))/len(total)).tolist(),
                **projected_information(j,n))


def compare(records, floor=FLOOR):
    common = [x for x in records if all(x[k]['nuisance_rank']==2 for k in ('reference','I-A','T-A'))]
    result = {}
    for mode in ('fixed','profiled'):
        resolved = [x for x in common if np.linalg.norm(x['reference'][mode])>=floor]
        result[mode] = dict(groups=len(resolved), excluded_low_reference=len(common)-len(resolved),
                            excluded_rank=len(records)-len(common), wrong={k:int(sum(
                                np.dot(x[k][mode],x['reference'][mode])<=0 for x in resolved))
                                for k in ('I-A','T-A')})
    return result


def load(archive, name, item):
    with np.load(g.check(archive/name,item),allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def linear_prediction(moment, net, frame, view, width, albedo, eta):
    tangent = frame[:,:,:2]
    squared = width.square()
    q = torch.diag_embed(squared if eta else squared.mean(-1,keepdim=True).expand_as(squared))
    features,masses = moment.physical(frame[:,:,2],view,q,tangent)
    return net(features.float())*SCALE*reflectance(masses,albedo)


def main(out):
    start = monotonic()
    require(out==pilot.REFERENCE and not out.exists(),'Expected fresh reference preparation output')
    out.mkdir()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    results = pilot.ROOT/'docs/results'
    prior = g.read(results/'publication_gate27/complete-v1/frozen-artifact-manifest.json')
    legacy = Path(g.read(results/'publication_gate27/complete-v1/execution-manifest.json')['batch'])
    policy = g.read(legacy/'freeze.json')
    require(g.digest(legacy/'freeze.json')==prior['freeze_sha256'],'Detached Gate 27 freeze')
    inputs = prior['files']
    held = load(legacy,'reference/held.npz',inputs['reference/held.npz'])
    specs = [(ids,center) for ids in policy['nuisance']['held_multiview_rows']
             for center in policy['nuisance']['centers']]
    fields = np.stack([held['fields'][ids] for ids,_ in specs])
    offsets = np.stack([held['offsets'][center*9:center*9+9] for _,center in specs])
    nominal = np.stack([held['components'][ids,center*9:center*9+9] for ids,center in specs])
    target = np.stack([held['components'][ids,0] for ids,_ in specs])
    eligible = np.stack([held['eligible'][ids,0]&held['eligible'][ids,center] for ids,center in specs])
    scales = [-policy['nuisance']['log_width_difference'],policy['nuisance']['log_width_difference']]
    bounds = dict(reference_directions=12_000_000, light_projection=4096)
    budget = g27.CounterBudget(bounds,start+900)
    lights = [Environment(v,budget.charge) for v in policy['lights'].values()]
    varied = np.empty((2,*nominal.shape),dtype=np.float64)
    converged = np.ones(eligible.shape,dtype=bool)
    convergence = []
    for s, scale in enumerate(scales):
        for k,(group,_) in enumerate(specs):
            for j,row in enumerate(fields[k]):
                moved = row.copy()
                moved[6:] *= np.exp(scale)
                fine, checks, _ = g27.converged(moved,offsets[k],lights,policy,budget,
                                                {'held':0},'held')
                varied[s,k,j] = fine[0]
                converged[k,j] &= checks[-1]['passed']
                convergence.append(dict(group=k,row=group[j],log_width=scale,checks=checks))
    f0 = np.asarray(policy['color'])*policy['metallic']+.04*(1-policy['metallic'])
    h = policy['difference_step']
    panel = dict(fields=fields,offsets=offsets,nominal=nominal,target=target,eligible=eligible&converged,
                 varied=varied,log_width_difference=scales[-1],h=h,f0=f0,
                 color=np.asarray(policy['color']),metallicity=policy['metallic'])
    np.savez(out/'panel.npz',**panel)

    native = g.read(results/'anisotropic_geometry/learned-transfer-v1/native-preparation.json')
    weights, scalar, rotation = read_assets(native['assets'])
    with patch.object(anchor.base,'fixed_rotation',lambda:rotation.copy()):
        moment = NativeMoments(anchor.ScalarAnchor(**scalar)).double().requires_grad_(False)
    moment.map.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()},strict=True)
    manifests = {arm:g.read(results/f'anisotropic_geometry/{name}/artifact-manifest.json')
                 for arm,name in (('I-A','analytic-pivot-v1'),('T-A','learned-transfer-v1'))}
    records = []
    rgb_errors = {'I-A': [], 'T-A': []}
    all_preds = {}
    for l, light in enumerate(policy['lights']):
        for seed in policy['seeds']:
            obs = np.empty((2,3,*fields.shape[:2],9,3))
            for a,arm in enumerate(('I-A','T-A')):
                kind = ('scalar','V2')[a]
                m = manifests[arm]
                tag = f'{light}-{seed}-{kind}/weights.npz'
                file = g.check(Path(m['output'])/tag,m['files'][tag])
                key = f'{light}-{seed}-{arm}'
                (out/(key+'.npz')).write_bytes(file.read_bytes())
                net = load_state(out/(key+'.npz'))
                rows = torch.from_numpy(np.repeat(fields.reshape(-1,8),9,axis=0))
                offs = torch.from_numpy(np.repeat(offsets[:,None],3,axis=1).reshape(-1,2))
                frame, view = frame_and_view(rows,offs)
                with torch.no_grad():
                    for s,scale in enumerate((0.,*scales)):
                        value = linear_prediction(moment,net,frame,view,rows[:,6:]*np.exp(scale),
                                                  rows.new_tensor(f0),a)
                        obs[a,s] = value.numpy().reshape(*fields.shape[:2],9,3)
                all_preds[key] = obs[a]
                delta = nominal[:,:,0,l,0]+obs[a,0,:,:,0]-target[:,:,l,2]
                rgb_errors[arm].extend(np.square(delta[panel['eligible']]).ravel().tolist())
            for k, use in enumerate(panel['eligible']):
                if use.sum()<2:
                    continue
                true = target[k,use,l,2]
                row = dict(light=light,seed=seed,group=k,views=int(use.sum()))
                for label in ('reference','I-A','T-A'):
                    specular = nominal[k,use,:,l,1] if label=='reference' else obs[('I-A','T-A').index(label),0,k,use]
                    jac_width = (varied[1,k,use,0,l,1]-varied[0,k,use,0,l,1]) if label=='reference' else (
                        obs[('I-A','T-A').index(label),2,k,use,0]-obs[('I-A','T-A').index(label),1,k,use,0])
                    y = nominal[k,use,:,l,0]+specular
                    row[label] = profile(y[:,0],true,derivative(y.swapaxes(0,1),h,True),
                                         np.stack((specular[:,0],jac_width/(scales[1]-scales[0])),-1))
                records.append(row)
    np.savez(out/'own-mass-predictions.npz',**all_preds)
    g.write(out/'evaluation.json',dict(pooled=compare(records), records=records,
                held_rgb_rmse={k:float(np.sqrt(np.mean(v))) for k,v in rgb_errors.items()},
                convergence=convergence, eligible=panel['eligible'].tolist(),
                original_reference=dict(held=inputs['reference/held.npz'],freeze=prior['freeze_sha256']),
                work=dict(budget.work), ceilings=bounds, wall_seconds=monotonic()-start))
    summary = dict(output=str(out),files={p.name:g.item(p) for p in sorted(out.iterdir())},
                   groups=[dict(rows=ids,center=k) for ids,k in specs],max_directions=bounds['reference_directions'])
    g.write(out/'manifest.json',summary)
    print(sha256((out/'manifest.json').read_bytes()).hexdigest())


if __name__=='__main__':
    main(Path(sys.argv[1]))
