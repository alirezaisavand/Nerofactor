"""Read-only identity projection for Bell-v3 versus historical L2 initialization.

No model construction or loading. The live checkpoint signature is never changed.
"""
import ast
from copy import deepcopy
from hashlib import sha256
import json
from types import SimpleNamespace
from benchmarks import bell_material_geometry_gate13 as base
from infrastructure.material_variants import CORE,identity
from infrastructure.signatures import require

KEY='_a_variant_signature'


def signature(cfg,effective):
    implementation=identity(CORE,dict(network='material',reg_mat=cfg['regularization_version']!='disabled_v1',shader_cfg=cfg))
    return sha256(json.dumps(dict(implementation=implementation,shader=effective),sort_keys=True,allow_nan=False).encode()).digest()


def contract():
    tree=ast.parse((base.ROOT/'scientific_sources/material_a/network/field.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MCShadingNetwork')
    defaults=next(ast.literal_eval(n.value) for n in cls.body if isinstance(n,ast.Assign)
                  and any(isinstance(t,ast.Name) and t.id=='default_cfg' for t in n.targets))
    live,anchor=deepcopy(base.SHADER),deepcopy(base.old.SHADER)
    require({k:v for k,v in live.items() if k!='known_environment'}==
            {k:v for k,v in anchor.items() if k!='known_environment'} and
            live['known_environment']!=anchor['known_environment'],'Only the declared illumination may differ')
    le,ae=dict(defaults,**live),dict(defaults,**anchor)
    return dict(excluded_state_keys=[KEY],live_effective_shader=le,anchor_effective_shader=ae,
                live_signature_hex=signature(live,le).hex(),anchor_signature_hex=signature(anchor,ae).hex())


def valid_record(value,expected):
    c=contract()
    require(set(value)=={'variant','seed','state_sha256','anchor_projection_sha256','live_signature_hex',
                        'anchor_signature_hex','shared_state_excludes'} and
        value['variant']==expected['variant']==CORE and value['seed']==expected['seed']==base.POLICY['seed'] and
        value['anchor_projection_sha256']==expected['state_sha256'] and
        value['live_signature_hex']==c['live_signature_hex'] and value['anchor_signature_hex']==c['anchor_signature_hex'] and
        value['shared_state_excludes']==[KEY] and value['state_sha256']!=value['anchor_projection_sha256'] and
        len(value['state_sha256'])==64 and all(ch in '0123456789abcdef' for ch in value['state_sha256']),
        'Initialization record does not prove the frozen shared-state identity')
    return True


def initial_identity(shader,cfg,expected,state_hash,torch,witness=None):
    c=contract()
    require(cfg==base.SHADER and shader.cfg==c['live_effective_shader'] and shader.material_variant==CORE,
            'Unexpected live material/configuration identity')
    require(expected['seed']==base.POLICY['seed'] and expected['variant']==CORE,'Foreign initialization anchor')
    actual=shader.state_dict();before=state_hash(shader)
    require(KEY in actual and actual[KEY].dtype==torch.uint8 and tuple(actual[KEY].shape)==(32,),
            'Missing/invalid live behavior signature')
    live=bytes(actual[KEY].detach().cpu().numpy()).hex()
    require(live==c['live_signature_hex'] and live!=c['anchor_signature_hex'],
            'Live Bell-v3 signature must remain exact and distinct from historical L2')
    # Hash a shallow READ-ONLY dictionary view. Every other name, dtype, shape
    # and byte goes through the accepted full-state hash unchanged.
    projected=dict(actual,**{KEY:torch.as_tensor(list(bytes.fromhex(c['anchor_signature_hex'])),dtype=torch.uint8)})
    projected_hash=state_hash(SimpleNamespace(state_dict=lambda:projected))
    unchanged=state_hash(shader)==before
    if witness is not None:
        base.write(witness,dict(actual_state_sha256=before,expected_anchor=expected,
            projected_state_sha256=projected_hash,live_state_unchanged=unchanged,
            live_signature_hex=live,anchor_signature_hex=c['anchor_signature_hex'],
            excluded_state_keys=[KEY],numerical_state_entries=len(actual)-1,
            passed=unchanged and projected_hash==expected['state_sha256']))
    require(unchanged and projected_hash==expected['state_sha256'],
            'Fresh weights/buffers differ after the sole read-only illumination-signature projection')
    result=dict(state_sha256=before,variant=CORE,seed=expected['seed'],anchor_projection_sha256=projected_hash,
                live_signature_hex=live,anchor_signature_hex=c['anchor_signature_hex'],shared_state_excludes=[KEY])
    valid_record(result,expected)
    return result
