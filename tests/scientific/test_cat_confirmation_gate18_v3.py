from pathlib import Path

import pytest

from benchmarks import cat_confirmation_gate18_v3 as m
from experiments import cat_confirmation_gate18_v3 as run
from infrastructure.signatures import SignatureError


def test_replay_all_saved_reference_gates(tmp_path):
    output=tmp_path/'replay.json'
    run.prepare_admission(output)
    data=m.read(output)
    committed=m.read(m.ROOT/m.ADMISSION)
    assert data['admission_status']=='verified_archived_reference_training_unstarted'
    assert data['support']==committed['support'] and data['reference_receipt']==committed['reference_receipt']
    assert len(data['reprojection_replay']['rows'])==22
    assert max(x['independent_fp64'] for x in data['reprojection_replay']['rows'].values())<3e-5


def test_summary_roundoff_exception_does_not_weaken_other_gates():
    f=m.source_freeze()
    root=Path(f['host_output'])/'reference'
    c=93
    cal=m.numeric(root/'calibration.npz')
    i=m.PANEL.index(c)
    ray=m.numeric(root/f'rays-{c}.npz')
    reported=dict(m.read(root/'receipt.json')['geometry'][str(c)])
    del reported['cpu_witnesses'],reported['labels']
    replay=dict(reported,reprojection_pixels=reported['reprojection_pixels']-3.814697265625e-6)
    p,k=cal['pose'][i],cal['K'][i]
    assert run.compare_geometry(replay,reported,ray,p,k)['independent_fp64']<3e-5
    with pytest.raises(AssertionError,match='reprojection_pixels'):
        run.compare_geometry(replay,dict(reported,reprojection_pixels=1e-4),ray,p,k)
    with pytest.raises(SignatureError,match='original scientific limit'):
        run.compare_geometry(replay,dict(reported,reprojection_pixels=2.1e-4),ray,p,k)
    with pytest.raises(AssertionError,match='intersection_abs'):
        run.compare_geometry(replay,dict(reported,intersection_abs=reported['intersection_abs']*2),ray,p,k)


def test_continuation_binds_verified_archive_without_reference_generation():
    freeze=m.ROOT/m.FREEZE
    f=m.freeze(freeze,m.digest(freeze))
    old=m.source_freeze()
    assert f['phases']==[*m.ARMS,'held'] and not any(f['reference_work'].values())
    assert all(f[name]==old[name] for name in ('panel','lights','field','convergence','original_geometry_tolerances','steps','policy'))
    assert all(f['arms'][a]['trainer_sha256']==old['arms'][a]['trainer_sha256'] for a in m.ARMS)
    args=m.source_args()
    args.reference_verification_sha256=f['reference_admission']['sha256']
    p=m.paths(f)
    m.ensure_inputs(f,p)
    assert run.admitted_reference(f,args,m.archived_root(p),m.ROOT/m.ADMISSION)['support']==f['support']
    for compile_entry in (run.train_arm,run.verify_training,run.verify_held,run.analyze):
        assert compile_entry().__globals__['m'] is m
