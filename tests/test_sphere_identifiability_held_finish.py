"""Focused CPU checks for the frozen continuation boundary."""
from pathlib import Path

import numpy as np
import pytest

from experiments import sphere_identifiability_held_finish as finish
from experiments import sphere_stage2_hdr_quadrature as q


def test_continuation_limit_only_changes_eligibility():
    a=np.ones((2,1,3,3,3))
    b=a+.004
    for level in (18,19,20):
        ids,_=finish.CHOOSE21(a,b,np.array([level]))
        np.testing.assert_array_equal(ids,[0])
    with pytest.raises(ValueError,match=finish.STOP):
        finish.CHOOSE21(a,b,np.array([21]))
    with pytest.raises(ValueError,match=finish.STOP):
        finish.CHOOSE18(a,b,np.array([18]))
    ids,gates=finish.CHOOSE21(b,b,np.array([21]))
    assert not len(ids) and all(x['passed'] for group in gates for x in group)


def test_historical_prefix_reaches_original_stop_without_new_samples():
    f=finish.g.read(finish.ROOT/finish.FREEZE)
    old=Path(f['parent']['root'])
    if not old.exists():
        pytest.skip('Host V3 evidence unavailable')
    ar=Path(f['science']['panel']['archive']['held_root'])
    old_receipt=finish.archive(f,old)
    prefix=finish.historical_prefix(old,old_receipt)
    pixels=finish.view(f,ar,40)['pixel_indices']
    witness=[]
    requested=[]

    class NewSuffix(Exception):
        pass

    def fetch(rows,lo,hi,rep):
        requested.append((pixels[rows].tolist(),lo,hi,rep))
        raise NewSuffix

    with pytest.raises(NewSuffix):
        finish.integrate(pixels,prefix,fetch,lambda z:pytest.fail('Unexpected new capture'),witness.append)
    assert len(witness)==1
    assert witness[0]['pixel']==23350 and witness[0]['level']==18
    np.testing.assert_allclose(witness[0]['absolute'],.0037507693560621114,rtol=0,atol=2e-12)
    assert requested==[([23350],2**18,2**19,0)]
    assert q.MAX_LEVEL==18


def test_extension_can_pass_without_repeating_the_prefix():
    pixel=np.array([23350])
    prefix=[]
    old_sum=0.
    for level in range(13,19):
        end=2**level
        target_sum=4*end*(1.01 if level%2 else 1.)
        prefix.append(dict(rows=np.array([0]),begin=np.array(0 if level==13 else end//2),
                           end=np.array(end),sums=np.full((2,1,3,2,3),target_sum-old_sum)))
        old_sum=target_sum
    work=[]
    def fetch(rows,lo,hi,rep):
        work.append((lo,hi,rep))
        return np.full((1,3,2,3),4*(hi-lo))
    saved=[]
    stop=[]
    state,gates=finish.integrate(pixel,prefix,fetch,saved.append,stop.append)
    assert work==[(2**18,2**19,0),(2**18,2**19,1)] and len(saved)==len(stop)==1
    assert state['levels'].tolist()==[19] and all(t['passed'] for group in gates for t in group)
    reread,_=finish.replay(pixel,prefix,saved)
    for key in state:
        np.testing.assert_array_equal(state[key],reread[key])
