"""Bind Sphere training pixels to the authenticated raw Blender material IDs."""
from pathlib import Path

import numpy as np
from PIL import Image

from benchmarks import bell_nero_gate29 as gate
from infrastructure.signatures import require


def audit_roles(acquisition, freeze):
    acquisition=Path(acquisition)
    seal=gate.read(acquisition/'seal.json')
    require(gate.digest(acquisition/'seal.json')==freeze['acquisition_seal'] and seal['contrast_screen'],
            'Sphere acquisition seal does not match')
    authorization=gate.read(gate.check(acquisition/'authorization.json',seal['files']['authorization.json']))
    require(authorization['execution']['arms']=={'I':0,'A':1}, 'Unknown raw anisotropy settings')
    splits=freeze['splits']
    material_to_arm={}
    images=[]
    for arm,item in freeze['arms'].items():
        matches=set()
        for camera in splits['train']+splits['validation']:
            relative=f'sphere/{camera}.png'
            training=gate.check(Path(item['rgb_root'])/relative,item['files'][relative])
            with Image.open(training) as im:
                require(im.mode=='RGB','Unexpected Sphere training raster format')
                pixels=np.asarray(im)
            exact=[]
            for ident,material in (('I','isotropic'),('A','anisotropic')):
                raw=f'raw/0/{ident}/{camera}.png'
                with Image.open(gate.check(acquisition/raw,seal['files'][raw])) as im:
                    require(im.mode=='RGBA' and im.getchannel('A').getextrema()==(255,255),
                            'Unexpected raw Sphere image format')
                    if np.array_equal(pixels,np.asarray(im.convert('RGB'))):
                        exact.append((material,raw))
            require(len(exact)==1,f'Missing or ambiguous material match for {arm} camera {camera}')
            material,raw=exact[0]
            matches.add(material)
            images.append(dict(arm=arm,camera=int(camera),split='fitting' if camera in splits['train'] else 'validation',
                               material=material,training=relative,training_sha256=item['files'][relative]['sha256'],
                               raw=raw,raw_sha256=seal['files'][raw]['sha256']))
        require(len(matches)==1,'Mixed Sphere material within a training arm')
        material=matches.pop()
        require(material not in material_to_arm,'Duplicate Sphere material across training arms')
        material_to_arm[material]=arm
    require(set(material_to_arm)=={'isotropic','anisotropic'},'Incomplete Sphere material pair')
    return dict(acquisition_seal=freeze['acquisition_seal'],material_to_arm=material_to_arm,images=images)
