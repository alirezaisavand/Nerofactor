"""Bind a sealed I/A Donut acquisition to the unchanged native Stage-I trainers."""
from pathlib import Path

from benchmarks import bell_nero_gate29 as g, sphere_pair as pair
from experiments import donut_geometry_acquisition as acquisition, run_smoothcylinder_transfer as transfer
from infrastructure.signatures import require

# Architecture and source role are explicit and independent of launch order.
ARMS = {'N-I':('I','N-A',72), 'T-I':('I','T-A',144),
        'N-A':('A','N-A',72), 'T-A':('A','T-A',144)}


def admitted_inputs(root, seal_identity):
    """Return the four phase bindings only after an exact acquisition seal exists."""
    root=Path(root)
    seal=g.read(g.check(root/'training-seal.json',seal_identity))
    score=g.read(g.check(root/'acquisition-verification.json',seal['acquisition']))
    require(seal['protocol']==score['protocol']==acquisition.PROTOCOL and score['admitted'] is True
            and seal['material_roles']=={'I':'isotropic','A':'anisotropic'}
            and seal['split']==dict(fitting=list(pair.FIT),validation=list(pair.VAL),held=list(pair.HELD)),
            'Detached Donut role or acquisition seal')
    split=transfer.sphere.SPLIT
    for arm in ('I','A'):
        files=seal['inputs'][arm]
        transfer.sphere.validate(root/'training'/arm,files,split,files['cameras.json']['sha256'])
    require(seal['inputs']['I']['cameras.json']==seal['inputs']['A']['cameras.json'],'Paired camera bytes differ')
    return {arm:dict(files=seal['inputs'][material],rgb_root=str(root/'training'/material),features=features)
            for arm,(material,_,features) in ARMS.items()}


def trainer(arm):
    return transfer.generated_train(ARMS[arm][1])


def train(f,args,*work):
    material,_,features=ARMS[args.arm]
    require(Path(f['arms'][args.arm]['rgb_root']).name==material and f['arms'][args.arm]['features']==features,
            'Donut role or feature count mismatch')
    with transfer.shader(f,args.arm):
        trainer(args.arm)(f,args,*work)
