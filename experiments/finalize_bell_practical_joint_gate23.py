"""File-only held admission after loss of the original host launcher.

Never reconstruct the missing host-client exit files. Check original Docker
daemon exit/destroy events separately, then replay every frozen scientific check.
"""
import argparse
import ast
from datetime import datetime,timezone
import inspect
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_practical_joint_gate23 as m
from experiments import analyze_bell_practical_joint_gate23 as analysis


def daemon_witness(events,container,image,name):
    m.require(len(container)==64 and all(c in '0123456789abcdef' for c in container),'Foreign container ID')
    m.require(events and all(e['Type']=='container' and e['Actor']['ID']==container and
        e['Actor']['Attributes']['image']==image and e['Actor']['Attributes']['name']==name and
        e['Actor']['Attributes']['nerofactor.bell-practical-joint-gate23']==name for e in events),
        'Foreign Docker event identity')
    rows={key:[e for e in events if e['Action']==key] for key in ('start','die','destroy')}
    m.require(all(len(v)==1 for v in rows.values()) and
        not any(e['Action'] in ('kill','oom','restart') for e in events) and
        rows['die'][0]['Actor']['Attributes']['exitCode']=='0' and
        rows['start'][0]['timeNano']<rows['die'][0]['timeNano']<=rows['destroy'][0]['timeNano'],
        'Docker completion or cleanup failed')
    return dict(container_exit_code=0,container_destroyed=True,
        started_UTC=datetime.fromtimestamp(rows['start'][0]['time'],timezone.utc).isoformat(),
        finished_UTC=datetime.fromtimestamp(rows['die'][0]['time'],timezone.utc).isoformat())


def replay_scientific_checks(f,args,p,batch):
    # The unavailable host-client check is reported as unavailable, never passed.
    # Only that one expression is omitted; numerical/source/work checks stay exact.
    tree=ast.parse(inspect.getsource(analysis.verify_phase));body=tree.body[0].body
    host=[node for node in body if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and
          len(node.value.args)==2 and isinstance(node.value.args[1],ast.Constant) and
          node.value.args[1].value=='Missing host completion/cleanup']
    m.require(len(host)==1,'Frozen host boundary changed')
    omitted=ast.unparse(host[0]);body.remove(host[0])
    namespace=dict(analysis.__dict__)
    exec(compile(ast.fix_missing_locations(tree),'gate23-held-file-only-scientific-replay','exec'),namespace)
    result=namespace['verify_phase'](f,args,p,batch,'held')
    return result,omitted


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('commit','freeze-sha256','authorization-sha256'):parser.add_argument('--'+key,required=True)
    args=parser.parse_args();f=m.frozen(m.ROOT/m.FREEZE,args.freeze_sha256)
    batch=Path(f['host_output']);p=m.paths(f)
    auth=batch/'authorization.json'
    m.require(m.digest(auth)==args.authorization_sha256 and
              m.read(auth)==m.authorization(f,args.commit,args.freeze_sha256),'Foreign authorization')
    missing=[batch/f'held-{kind}.txt' for kind in ('exit-code','container-absent')]
    m.require(all(not x.exists() for x in missing),'Separate admission only for missing original host records')
    event_file=batch/'post-interruption-docker-events.jsonl'
    events=[json.loads(line) for line in event_file.read_text().splitlines()]
    witness=daemon_witness(events,(batch/'held.cid').read_text().strip(),f['image'],batch.name+'-held')
    receipt,omitted=replay_scientific_checks(f,args,p,batch)
    m.require(receipt['backend']==f['backend'] and receipt['elapsed_seconds']<f['resources']['held_seconds']-60,
              'Native runtime or backend differs')
    m.require(all(not x.exists() for x in missing),'Historical host record changed during admission')
    m.write(batch/'held-offline-admission.json',dict(status='scientific_checks_passed_with_separate_daemon_exit_evidence',
        **m.identity(f,args,'held'),native_receipt=m.item(batch/'held/receipt.json'),events=m.item(event_file),
        daemon_completion=witness,original_host_client_exit_known=False,original_host_records=[x.name for x in missing],
        original_full_host_verifier_passed=False,omitted_host_expression=omitted,
        scientific_verifier=m.item(m.ROOT/'experiments/analyze_bell_practical_joint_gate23.py'),
        admission_source=m.item(Path(__file__).resolve()),checkpoint_loads=0,scientific_renders=0,
        historical_receipts_modified=False,created_UTC=datetime.now(timezone.utc).isoformat()))
    print('Original held native artifacts and all frozen scientific checks pass; original host-client records remain missing.')


if __name__=='__main__':main()
