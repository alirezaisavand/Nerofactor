"""Stage only the pinned public FP16 files and configs. This program never loads tensors."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from experiments import stablenormal_gate36 as g
from infrastructure.signatures import require


def stage(plan):
    def download(task):
        model,spec,name,identity = task
        path = g.ASSETS/model/name
        path.parent.mkdir(parents=True,exist_ok=True)
        def verify(p):
            if 'sha256' in identity:
                g.check(p,identity)
            else:
                require(p.stat().st_size==identity['bytes'] and g.git_blob(p)==identity['git_blob'],
                        'Detached public config '+str(p))
        if path.exists():
            verify(path)
            return
        pending = path.with_suffix(path.suffix+'.partial')
        require(not pending.exists(),'Preserved partial download: '+str(pending))
        uri = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{name}"
        subprocess.run(['curl','-fsSL','--connect-timeout','30','--max-time','900',
                        '--max-filesize',str(identity['bytes']),'-o',str(pending),uri],check=True)
        verify(pending)
        pending.replace(path)
    tasks = [(k,s,n,i) for k,s in plan['models']['huggingface'].items() for n,i in s['files'].items()]
    with ThreadPoolExecutor(max_workers=3) as executor:
        for _ in executor.map(download,tasks):
            pass
    g.model_files(plan)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('freeze_sha256')
    stage(g.plan(parser.parse_args().freeze_sha256))
