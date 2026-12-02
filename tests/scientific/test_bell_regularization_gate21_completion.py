"""Verify the Gate 21 dispatch repair and the remaining-work boundary on CPU."""
from pathlib import Path

import numpy as np
import pytest

from experiments import bell_regularization_gate21_completion as c
from infrastructure.signatures import SignatureError


def test_original_generated_training_proves_missing_receipt_metadata():
    f = c.source_freeze()
    photo, prior = np.float32(.04), np.float32(.009)
    rows = [dict(completed_updates=step,RGB_loss=float(photo),material_prior=float(prior),
                 optimization_loss=float(photo+prior),diffuse_white_prior=.01,
                 gradient_interactions={'terms':{'diffuse_white':{'weighted_loss':.01,'gradient_l2':.2}}})
            for step in (1,*c.original.STEPS[1:])]
    d = c.verify_white_diagnostic(f,{},rows)
    assert d['coefficient']==.01 and d['recorded_in_native_receipt'] is False
    with pytest.raises(SignatureError,match='coefficient differs'):
        c.verify_white_diagnostic(f,{'diffuse_white_diagnostic_coefficient':.1},rows)
    rows[0]['gradient_interactions']['terms']['diffuse_white']['weighted_loss'] = .002
    with pytest.raises(SignatureError,match='does not match'):
        c.verify_white_diagnostic(f,{},rows)


def test_held_dispatch_keeps_original_training_identity():
    f = c.freeze(c.ROOT/c.FREEZE,c.original.digest(c.ROOT/c.FREEZE))
    original = c.source_freeze()
    assert f['phases']==['held'] and f['held_work']==original['held_work']
    assert f['held_roles']==original['held_roles'] and f['backend']==original['backend']
    assert c.paths(f,True)['trained']==Path('/inputs/trained')
    auth = c.authorization(f,'a'*40,c.original.digest(c.ROOT/c.FREEZE))
    assert auth['original_training']==c.SOURCE
    assert auth['optimizer_updates']==auth['checkpoint_loads']==auth['primary_rays']==0
    assert c.execute_held.__globals__['admitted_training'] is c.admitted_training
    assert c.execute_held.__globals__['solve'] is c.v1.held_solve
    with pytest.raises(SignatureError,match='Foreign Gate 21 held freeze'):
        c.freeze(c.ROOT/c.original.FREEZE,c.SOURCE['freeze_sha256'])
