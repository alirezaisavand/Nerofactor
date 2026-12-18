"""The existing Gate 23 synthetic compatibility measurement on Sphere receivers."""
from types import FunctionType, SimpleNamespace
from pathlib import Path

import numpy as np

from benchmarks import bell_practical_joint_gate23 as gate23
from experiments import render_bell_practical_joint_gate23 as inherited
from experiments import bell_illumination_reference_gate15 as reference
from experiments import train_sphere_stage2_transfer as training
from infrastructure.signatures import require


def identity(f,args,phase):
    return dict(protocol=f['protocol'],receiving_arm=f['receiving_arm'],
                commit=args.commit,freeze_sha256=args.freeze_sha256,
                authorization_sha256=args.authorization_sha256,phase=phase)


def panel_view(f,p):
    view=training.numeric_view(f,p,training.VALIDATION)
    ids=np.asarray(f['compatibility_panel']['pixel_ids'])
    rows=np.searchsorted(view['pixel_indices'],ids)
    np.testing.assert_array_equal(view['pixel_indices'][rows],ids)
    return {k:view[k][rows] for k in ('pixel_indices','position','normals','outgoing')}


def references(f,p,torch,tracer,record,charge,r):
    from experiments.donut_relighting_gate6_v1 import integrate
    g=SimpleNamespace(ROLES=('truth',),POINT_BATCH=gate23.original.g15.relight.POINT_BATCH,
                      DIRECTION_CHUNK=gate23.original.g15.relight.DIRECTION_CHUNK,
                      LIGHT=f['lights']['L1'])
    solve=FunctionType(integrate.__code__,dict(integrate.__globals__,g=g))
    raw=panel_view(f,p)
    view={k:a.astype(np.float64) if k!='pixel_indices' else a for k,a in raw.items()}
    material=inherited.fixed_material(view,f['compatibility_panel']['material'])
    def fetch(ids,n,kind):
        with torch.no_grad():
            z=solve(view,{'truth':material},ids['rows'],n,tracer,torch,charge)
        z['components']=np.moveaxis(z['components'],0,1)
        record(f'compatibility-{kind}-{n}.npz',z)
        return z
    state,refined,gates=reference.paired(view['pixel_indices'],fetch,('truth',),0,24)
    record('compatibility.npz',state)
    r['compatibility']=dict(refined=refined,convergence=gates)


def dispatch(f,args,p,phase):
    require(phase in ('reference','compatibility'),'Only synthetic compatibility in this worker')
    m=SimpleNamespace(**{**vars(gate23),'identity':identity})
    compatibility=FunctionType(inherited.compatibility.__code__,dict(inherited.compatibility.__globals__,
                                 m=m,panel_view=panel_view))
    execute=FunctionType(inherited.execute.__code__,dict(inherited.execute.__globals__,
                         m=m,references=references,compatibility=compatibility))
    return execute(f,args,p,phase)


def verify(f,args,root,phase):
    """Replay saved gate arithmetic before admitting the scalar receipt."""
    require((root/(phase+'-exit-code.txt')).read_text().strip()=='0'
            and (root/(phase+'-container-absent.txt')).read_text().strip()=='absent','Incomplete native compatibility phase')
    folder=root/phase
    r=gate23.read(folder/'receipt.json')
    require(all(r.get(k)==v for k,v in identity(f,args,phase).items())
            and r['status']=='complete' and r['cleanup_verified']
            and r['optimizer_returns']==r['checkpoint_loads']==0,'Foreign compatibility receipt')
    for name,item in r['outputs'].items():
        gate23.check(folder/name,item)
    if phase=='reference':
        pixels=np.asarray(f['compatibility_panel']['pixel_ids'])
        def fetch(ids,n,kind):
            return gate23.numeric(folder/f'compatibility-{kind}-{n}.npz')
        saved=gate23.numeric(folder/'compatibility.npz')
        state,refined,_=reference.paired(pixels,fetch,('truth',),0,24)
        for name,a in state.items():
            np.testing.assert_array_equal(a,saved[name])
        require(refined==r['compatibility']['refined'],'Synthetic panel refinement replay')
        work=24*sum(n*n for n in gate23.original.g15.BASE)+len(refined)*sum(n*n for n in gate23.original.g15.HIGH)
        require(r['counters']==dict(independent_shadow_directions=work,independent_BRDF_point_directions=work),
                'Synthetic panel work replay')
    else:
        from benchmarks.neural_observation_e16 import compatibility
        z=gate23.numeric(folder/'native-components.npz')
        ref=gate23.numeric(root/'reference/compatibility.npz')
        np.testing.assert_array_equal(z['pixel_indices'],ref['pixels'])
        measured=compatibility(z['components'][:,:,2],ref['components'][1,:,0,2],
                     abs(ref['components'][1,:,0,2]-ref['components'][0,:,0,2]),.001,.02)
        for name,value in measured.items():
            if isinstance(value,float):
                np.testing.assert_allclose(value,r['gate'][name],rtol=2e-12,atol=1e-15)
            else:
                require(value==r['gate'][name],'Native compatibility gate differs')
        require(measured['passed'] and measured['precision_adequate'] and r['counters']==f['compatibility_work']
                and r['scope']['RNG_and_modes_restored'],'Synthetic compatibility admission failed')
        public=gate23.read(gate23.check(folder/'public-admission.json',gate23.read(folder/'public-identity.json')))
        require(all(public.get(k)==v for k,v in identity(f,args,phase).items())
                and public['gate']==r['gate'],'Foreign public receipt')
    return r
