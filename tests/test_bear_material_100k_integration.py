import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
from types import SimpleNamespace

import pytest

from benchmarks.bell_nero_gate29 import item, read, write
from experiments import bear_material_100k as cli
from experiments import bear_material_100k_native as native
from experiments import prepare_bear_material_100k as resume
from experiments.bear_gate31 import identity
from infrastructure.signatures import SignatureError

FREEZE=cli.ROOT/cli.FREEZE


def test_staged_generated_dispatch_and_approval(tmp_path):
    digest=cli.digest(FREEZE)
    f=cli.plan(FREEZE,digest)
    for name,value in native.generated().items():
        assert sha256(value.encode()).hexdigest()==f['generated_trainer_SHA256'][name]
    cli.stage_source(f,tmp_path)
    root=tmp_path/'runtime-source'
    script=(
        "import sys; sys.path.insert(0,sys.argv[1]); "
        "from experiments import bear_material_100k as c, bear_material_100k_native as n; "
        "f=c.plan(c.ROOT/c.FREEZE,sys.argv[2]); "
        "assert f['extension']['checkpoint_reads']['total']==8; "
        "assert 'torch' not in sys.modules; "
        "assert all(compile(v,k,'exec') for k,v in n.generated().items()); print('staged')"
    )
    assert check_output(['python3','-I','-B','-c',script,str(root),digest],text=True).strip()=='staged'
    assert not list(root.rglob('*.pth'))
    args=SimpleNamespace(commit='a'*40,freeze_sha256=digest)
    auth=tmp_path/'authorization.json'
    exact=cli.authorization(f,args.commit,digest)
    write(auth,exact)
    args.authorization_sha256=cli.digest(auth)
    cli.approval(f,args,auth)
    changed=tmp_path/'changed.json'
    write(changed,dict(exact,checkpoint_reads=dict(exact['checkpoint_reads'],total=9)))
    args.authorization_sha256=cli.digest(changed)
    with pytest.raises(SignatureError,match='Exact Bear 100k'):
        cli.approval(f,args,changed)
    with pytest.raises(SignatureError,match='Foreign Bear 100k'):
        cli.plan(FREEZE,'0'*64)


def test_replay_gate_uses_archived_scientific_schema():
    baseline=read(cli.ROOT/cli.PARENT_META)['replay_witnesses']
    rows=deepcopy(baseline['scalar_rows'])
    rows[0]['wall_seconds']=12
    resume.replay_gate(baseline,baseline['sampling'],baseline['gaussian'],rows)
    rows[1]['gradient_groups']['outer_light']*=1.001
    with pytest.raises(SignatureError,match='gradient_groups.outer_light'):
        resume.replay_gate(baseline,baseline['sampling'],baseline['gaussian'],rows)
    gauss=deepcopy(baseline['gaussian'])
    gauss[0]['seed']-=8000
    with pytest.raises(SignatureError,match='tape chronology'):
        resume.replay_gate(baseline,baseline['sampling'],gauss,baseline['scalar_rows'])


def test_phase_local_loads_and_conditional_launcher(tmp_path,monkeypatch):
    archive=tmp_path/'archive.pth'
    archive.write_bytes(b'archive fixture')
    monkeypatch.setattr(native,'ARCHIVE',archive)
    calls=[]

    def load(stream,*,map_location):
        assert map_location=='cpu'
        calls.append(stream.name)
        return stream.read()

    def save(value,path):
        path.write_bytes(value)

    torch=SimpleNamespace(save=save,load=load)
    receipt={}
    step=20000
    own=tmp_path/f'checkpoint-{step:05d}.pth'
    with native.checkpoint_window(torch,tmp_path,(step,),item(archive),receipt) as restore:
        with pytest.raises(SignatureError,match='Unauthorized'):
            torch.load(archive,map_location='cpu')
        assert restore()==archive.read_bytes()
        with pytest.raises(SignatureError,match='already used'):
            restore()
        torch.save(b'owned fixture',own)
        assert torch.load(own,map_location='cpu')==b'owned fixture'
        with pytest.raises(SignatureError,match='Unauthorized'):
            torch.load(own,map_location='cpu')
    assert len(calls)==2 and receipt['checkpoint_loads']==receipt['archived_checkpoint_loads']==1
    assert torch.load is load and torch.save is save
    launch=(cli.ROOT/'experiments/run_bear_material_100k.sh').read_text().split('launch replay',1)[1]
    replay,after=launch.split('admit-replay',1)
    follow,held=after.split('launch held',1)
    assert 'checkpoint-08000.pth' in replay and 'checkpoint-10000.pth' not in replay
    assert 'checkpoint-10000.pth' in follow and 'replay-admission.json' in follow
    assert 'checkpoint-100000.pth' in held and 'src=$out/continuation,dst=' not in held


def test_replay_admission_requires_exact_phase_identity(tmp_path):
    digest=cli.digest(FREEZE)
    f=cli.plan(FREEZE,digest)
    args=SimpleNamespace(commit='a'*40,freeze_sha256=digest,authorization_sha256='b'*64)
    spec=f['extension']['replay']
    receipt=dict(identity(f,args,'admit-replay'),passed=True,archived_step=8000,steps=[8000,8001],
                 archived_checkpoint=spec['archived_identity'],owned_checkpoint_reads=0,
                 archive_checkpoint_reads=1,indices=spec['photometric_index_sha256'])
    p=tmp_path/'admission.json'
    write(p,receipt)
    assert cli.check_replay_admission(f,args,p)==receipt
    p.write_text(json.dumps(dict(receipt,steps=[0,1])))
    with pytest.raises(SignatureError,match='Mandatory Bear replay admission'):
        cli.check_replay_admission(f,args,p)
