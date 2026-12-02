"""CPU checks for quantization ambiguity and acquisition-before-mask admission."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest

from benchmarks import bell_practical_gate22_v2 as b
from experiments import bell_practical_acquisition_gate22_v2 as acquisition
from experiments import bell_practical_gate22 as entry


def test_linear_mask_retains_subquantization_radiance_and_reports_black():
    image=np.zeros((128,128,3),float)
    image.reshape(-1,3)[[1,2],0]=[.02,1e-8]
    truth=np.zeros(128**2,bool)
    truth[[1,2,3]]=True
    png=b.linear_to_srgb(image)
    d=b.mask_diagnostics(image,png,truth)
    assert d['srgb']['support']==1 and d['linear']['support']==2
    assert d['positive_lost_through_quantization']==1
    assert d['exact_black_foreground']==1 and not d['linear_sufficient']
    truth[3]=False
    assert b.mask_diagnostics(image,png,truth)['linear_sufficient']
    for invalid in (np.full_like(image,np.nan),np.full_like(image,-1.)):
        with pytest.raises(ValueError):b.linear_mask(invalid)


def test_all_camera_diagnostics_saved_before_mask_failure(tmp_path):
    root=tmp_path
    out=root/'acquisition'
    out.mkdir()
    image=np.zeros((128,128,3),float)
    truth=np.zeros(128**2,bool)
    truth[1]=True
    png=b.linear_to_srgb(image)
    ids=np.array([1])
    f=dict(acquisition=str(root),reference_root=str(root),splits=dict(train=['0'],validation=['58']),
           reused_execution={},reused_files={},new_missing_total=118,max_refined=128)
    for name in ('patches','linear','images'):
        (out/name).mkdir()
    for c in range(128):
        for name,suffix in (('patches','npz'),('linear','npy'),('images','png')):
            (out/name/f'{c}.{suffix}').write_bytes(b'fixture')
    files={str(p.relative_to(out)):{} for p in out.rglob('*') if p.is_file()}
    report=dict(status='complete',cleanup_verified=True,commit='test',freeze_sha256='test',
        authorization_sha256='test',reused_execution={},outputs=files,
        cameras={str(c):dict(refined=[],segmentation=b.mask_diagnostics(image,png,truth),
                 provenance='original-v1' if c<10 else 'continuation-v2') for c in range(128)},
        counters=dict(independent_shadow_directions=118*327680,independent_BRDF_point_directions=118*327680))
    for c in range(10):
        for group,suffix in (('patches','npz'),('linear','npy'),('images','png')):
            f['reused_files'][f'acquisition/{group}/{c}.{suffix}']={}
    b.write(out/'receipt.json',report)
    patch_arrays=dict(grids=np.array([[256],[512]]),visibility=np.array([[0],[0]]))
    args=SimpleNamespace(commit='test',freeze_sha256='test',authorization_sha256='test')
    with patch.object(acquisition,'rows',return_value=(dict(hit=truth),{},None,ids)), \
         patch.object(acquisition,'numeric',return_value=patch_arrays), \
         patch.object(b,'assemble',return_value=(image,png,{})), \
         patch.object(b,'check',side_effect=lambda p,i:p), \
         patch.object(acquisition.np,'load',return_value=image), \
         patch.object(acquisition.Image,'open',return_value=png):
        with pytest.raises(ValueError,match='linear-image mask ambiguity'):
            acquisition.stage(f,args,root)
    saved=b.read(root/'segmentation-verification.json')
    assert len(saved['cameras'])==128 and not saved['linear_masks_admitted']
    assert (root/'acquisition-verified.json').exists()
    assert not (root/'training').exists()


def test_versioned_generated_dispatch():
    sha=b.geometry.digest(b.ROOT/b.FREEZE)
    f=b.plan(sha)
    args=SimpleNamespace(commit='fixture',freeze_sha256=sha,authorization_sha256='fixture')
    with patch.object(entry,'b',b),patch.object(entry,'acquisition',acquisition),ExitStack() as stack:
        entry.bindings(stack,f,args)
        assert entry.lifecycle.g.freeze(sha)['new_missing_total']==8275
        assert entry.lifecycle.context(f,args)['protocol']==b.PROTOCOL
        assert entry.acquisition is acquisition
        with pytest.raises(ValueError):entry.lifecycle.g.freeze('foreign')


def test_persisted_arrays_precede_diagnostics_and_no_mask_assert_in_native():
    import inspect
    code=inspect.getsource(acquisition.reference_images)
    assert "for camera in range(10,128)" in code
    assert code.index("save(out/'patches'")<code.index("segmentation=b.mask_diagnostics")
    assert "Image mask ambiguous" not in code
