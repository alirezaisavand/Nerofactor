from pathlib import Path
import subprocess
import sys

from benchmarks.bell_nero_gate29 import read
from experiments.bear_initialization_gate32 import FREEZE as V1
from experiments.bear_initialization_gate32_v2 import FREEZE, PROTOCOL, authorization, binding, core, plan
from infrastructure.stage_sources import ROOT, digest


def test_metadata_only_successor_stages_the_actual_native_import_closure(tmp_path):
    old=read(ROOT/V1)
    f=plan(digest(ROOT/FREEZE))
    assert {k for k in old if old[k]!=f[k]}=={'protocol','output','launcher','native_sources'}
    assert all(f['native_sources'][k]==v for k,v in old['native_sources'].items())
    audit=read(ROOT/f['failed_launch']['import_check']['path'])
    assert {k for k in f['native_sources'] if k.startswith('docs/')}==set(audit['required_metadata'])
    a=authorization(f,'fixture',digest(ROOT/FREEZE))
    assert a['protocol']==PROTOCOL and a['arm_order']==old['arms']
    assert a['historical_checkpoint_reads']==0 and a['retries']==0
    output=Path(f['output'])
    inventory_before={p.name for p in output.iterdir()} if output.is_dir() else None
    with binding():
        core.stage(f,tmp_path)
    root=tmp_path/'runtime-source'
    cmd=[sys.executable,'-I','-B','-c',
         'import sys,importlib;sys.path.insert(0,".");[importlib.import_module(n) for n in sys.argv[1:]]',
         *audit['modules']]
    subprocess.run(cmd,cwd=root,check=True,capture_output=True)
    assert not (root/'docs/results/publication_gate31/geometry-v2').exists()
    assert ({p.name for p in output.iterdir()} if output.is_dir() else None)==inventory_before
