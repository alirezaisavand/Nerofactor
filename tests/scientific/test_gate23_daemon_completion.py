"""Completion evidence must reject unsuccessful or foreign containers."""
import copy
import pytest
from experiments.finalize_bell_practical_joint_gate23 import daemon_witness


def events():
    return [dict(Type='container',Action=action,time=i,timeNano=i,
        Actor=dict(ID='a'*64,Attributes=dict(image='image',name='name',exitCode='0',
            **{'nerofactor.bell-practical-joint-gate23':'name'})))
        for i,action in enumerate(('start','die','destroy'),1)]


def test_daemon_success_and_rejection():
    assert daemon_witness(events(),'a'*64,'image','name')['container_exit_code']==0
    for key in ('exit','image','id','destroy'):
        rows=copy.deepcopy(events())
        if key=='exit':rows[1]['Actor']['Attributes']['exitCode']='137'
        elif key=='image':rows[0]['Actor']['Attributes']['image']='foreign'
        elif key=='id':rows[0]['Actor']['ID']='b'*64
        else:rows.pop()
        with pytest.raises(ValueError):daemon_witness(rows,'a'*64,'image','name')
