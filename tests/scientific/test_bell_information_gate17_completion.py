from pathlib import Path

import pytest

from benchmarks import bell_information_gate17_completion as m
from experiments import bell_information_gate17_completion as entry
from infrastructure.signatures import SignatureError


def test_original_saved_training_passes_actual_corrected_file_verifier():
    path=m.ROOT/m.FREEZE
    f=m.freeze(path,m.digest(path))
    batch=Path(f['host_output'])
    p=m.paths(f)
    run,h,old,information=entry.verify_saved_training(f,None,p,batch)
    assert run['optimizer_returns']==len(h)==len(old)==10000
    assert len(information['refreshes'])==19
    assert run['outputs']['tensor-physical-admission.npz']
    assert 'physical-tensor-admission.npz' not in run['outputs']
    assert m.admitted_training(f,p)==run
    assert not (p['trained']/'held').exists()


def test_staged_dispatch_uses_only_held_and_archive_paths():
    run=entry.held_execution()
    analyze=entry.analysis_entry()
    assert run.__globals__['m'] is analyze.__globals__['m'] is m
    assert 'admitted_training' in run.__code__.co_names
    assert 'trained' in analyze.__code__.co_consts
    assert 'verify_training' in analyze.__code__.co_names
    path=m.ROOT/m.FREEZE
    f=m.freeze(path,m.digest(path))
    assert f['phases']==['held']
    assert f['held_work']==m.source_freeze()['held_work']
    assert f['new_optimizer_updates']==f['new_checkpoint_loads']==0
    with pytest.raises(SignatureError,match='Foreign Gate 17 continuation freeze'):
        m.freeze(m.ROOT/m.original.FREEZE,m.SOURCE_FREEZE)
