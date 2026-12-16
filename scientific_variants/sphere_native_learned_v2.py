"""Native Stage-I shader binding for frozen approximate V2 moments."""
from contextlib import contextmanager
from hashlib import sha256
from inspect import getsource
from pathlib import Path
from textwrap import dedent
from unittest.mock import patch

import numpy as np
import torch

from infrastructure.signatures import require
from scientific_variants import sphere_anchored_moments as anchored
from scientific_variants.sphere_v2_real import NativeMoments, bounded_local
from scientific_variants.geometry_spd_appearance_gate28 import reflectance
from scientific_variants.geometry_tensor_ide_v1 import bind_method


def numeric(path,identity):
    with path.open('rb') as stream:
        h=sha256()
        for chunk in iter(lambda:stream.read(1<<20),b''):
            h.update(chunk)
        require(h.hexdigest()==identity,'Native moment asset identity differs')
        stream.seek(0)
        with np.load(stream,allow_pickle=False) as data:
            return {k:data[k] for k in data.files}


def read_assets(identities):
    require(set(identities)=={'weights','scalar_anchor','fixed_rotation'},'Unexpected native asset inventory')
    weights,scalar,rotation=(numeric(Path(identities[k]['path']),identities[k]['sha256'])
                             for k in ('weights','scalar_anchor','fixed_rotation'))
    require(set(rotation)=={'matrix'} and set(scalar)=={'cosine','log_q','table'},'Native table fields differ')
    return weights,scalar,rotation['matrix']


bandwidth=bind_method(anchored.base.bandwidth, [('spd.bounded_local(x)', 'bounded_local(x)')],
                      bounded_local=bounded_local)


def shader_class(parent,*,eta,assets,implementation='reference'):
    """Keep the native body and share a zero-initialized physical tensor head."""
    weights,table,rotation=assets
    scalar_class, moments_class = anchored.ScalarAnchor, NativeMoments
    if implementation=='fused':
        from scientific_variants.sphere_v2_fast import FastAnchor, FastMoments
        scalar_class, moments_class = FastAnchor, FastMoments
    require(implementation in ('reference','fused'),'Unknown V2 implementation')
    require(eta in (0,1) and rotation.shape==(72,72) and np.isfinite(rotation).all(),
            'Unexpected learned moment binding')

    class PhysicalShader(parent):
        def __init__(self,cfg):
            super().__init__(cfg)
            require(not self.cfg['human_light'],'Human lighting is outside the Sphere pilot')
            reference=self.outer_light[0].weight_v
            devices=[reference.device.index] if reference.is_cuda else []
            # Building the adapter must not advance the renderer's shared RNG.
            with torch.random.fork_rng(devices=devices):
                self.outer_light[0]=anchored.base.widen(self.outer_light[0]).to(reference)
                self.inner_light[0]=anchored.base.widen(self.inner_light[0]).to(reference)
                # The matrix is generated and authenticated offline. Native
                # construction does not depend on SciPy SH APIs.
                with patch.object(anchored.base,'fixed_rotation',lambda:rotation.copy()):
                    self.physical=moments_class(scalar_class(**table))
                keys=self.physical.map.state_dict()
                require(set(keys)==set(weights) and all(weights[k].dtype==np.float32 and
                        weights[k].shape==v.shape and np.isfinite(weights[k]).all() for k,v in keys.items()),
                        'Wrong frozen V2 numeric map')
                self.physical.map.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()},strict=True)
                self.physical=self.physical.to(reference).requires_grad_(False)
                self.tensor=torch.nn.Parameter(reference.new_zeros((6,256)))
                self.tensor_bias=torch.nn.Parameter(reference.new_zeros(6))

        def physical_inputs(self,normals,views,features):
            logits=torch.nn.functional.linear(features,self.tensor,self.tensor_bias)
            tangent=anchored.base.spd.frame(normals)
            q=bandwidth(logits,tangent,eta)
            feature,mass=self.physical.physical(normals,views,q,tangent)
            det=q[:,0,0]*q[:,1,1]-q[:,0,1]*q[:,1,0]
            return feature,mass,det.sqrt()[:,None]

    source=dedent(getsource(parent.forward))
    fg=source[source.index('    fg_uv ='):source.index('    specular_color =')]
    PhysicalShader.forward=bind_method(parent.forward,[
        ('roughness = self.roughness_predictor(torch.cat([feature_vectors, points], -1))',
         'angular, mass, roughness = self.physical_inputs(normals, view_dirs, feature_vectors)'),
        ('reflective, roughness,','reflective, angular,'),
        (fg,'    specular_ref = reflectance(mass,specular_albedo)\n')],reflectance=reflectance)
    PhysicalShader.predict_specular_lights=bind_method(parent.predict_specular_lights,[
        ('ref_roughness = self.sph_enc(reflective, roughness)','ref_roughness = roughness')])
    PhysicalShader.predict_diffuse_lights=bind_method(parent.predict_diffuse_lights,[
        ('light = self.outer_light(ref)','light = self.outer_light(torch.cat((ref,ref),-1))')])
    return PhysicalShader


@contextmanager
def bind(field,renderer,*,eta,assets,implementation='reference'):
    """Scope renderer construction to the approved variant only."""
    require(field.AppShadingNetwork is renderer.AppShadingNetwork,'Native shader aliases differ')
    candidate=shader_class(field.AppShadingNetwork,eta=eta,assets=assets,implementation=implementation)
    with patch.object(field,'AppShadingNetwork',candidate),patch.object(renderer,'AppShadingNetwork',candidate):
        yield
