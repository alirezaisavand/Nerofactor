"""CPU fixtures for actual launcher mounts, evidence collection and pooled reporting."""
import json
from pathlib import Path
import subprocess
import numpy as np
import pytest
from benchmarks import bell_practical_joint_gate23 as m
from experiments.analyze_bell_practical_joint_gate23 import (
    residual_sums,pool_scores,interaction_sums,pool_interactions)


LAUNCHER=m.ROOT/'experiments/run_bell_practical_joint_gate23.sh'


def test_actual_fitting_mount_branch_isolates_earlier_outputs(tmp_path):
    source=LAUNCHER.read_text()
    branch=source.split('for phase in reference compatibility Final-Ambient-Joint held; do\n',1)[1].split('    name=',1)[0]
    out=tmp_path/'batch';out.mkdir();data=tmp_path/'data';data.mkdir()
    for folder in ('reference','compatibility','admitted-compatibility'):(out/folder).mkdir()
    (out/'reference/truth.npz').write_bytes(b'earlier scientific reference')
    script='set -eu\nout=$1\nphase=Final-Ambient-Joint\ndeclare -A roots\nroots[data]=$2\n'+branch
    script+='\nprintf "%s\\n" "$output_root" "${mounts[@]}"\n'
    lines=subprocess.run(['bash','-c',script,'fixture',str(out),str(data)],check=True,text=True,capture_output=True).stdout.splitlines()
    assert lines==[str(out/'fitting-worker'),'--mount',f'type=bind,src={data},dst=/inputs/data,readonly',
        '--mount',f'type=bind,src={out}/admitted-compatibility,dst=/inputs/compatibility,readonly']
    assert (out/'fitting-worker').is_dir() and not (out/'fitting-worker'/m.ARM).exists()
    assert '--mount "type=bind,src=$output_root,dst=/outputs"' in source
    assert '--mount "type=bind,src=$out,dst=/outputs"' not in source
    for accessible in (data,out/'fitting-worker',out/'admitted-compatibility'):
        assert accessible not in (out/'reference/truth.npz').parents
    assert source.index('collect_fitting_output\n')>source.index('docker rm --force')


@pytest.mark.parametrize('status',['complete','failed'])
def test_actual_collection_preserves_native_bytes_and_partial_identity(tmp_path,status):
    source=LAUNCHER.read_text()
    function='collect_fitting_output() {'+source.split('collect_fitting_output() {',1)[1].split('\ncleanup() {',1)[0]
    native=tmp_path/'fitting-worker'/m.ARM;native.mkdir(parents=True)
    receipt=native/'recovery.json';receipt.write_text(json.dumps(dict(status=status,commit='native-source-identity')))
    (native/'partial-map.npz').write_bytes(b'unchanged fixture bytes')
    before={x.name:(m.item(x),x.stat().st_ino) for x in native.iterdir()}
    script='set -eu\nout=$1\nphase=Final-Ambient-Joint\n'+function+'\ncollect_fitting_output\ncollect_fitting_output\n'
    subprocess.run(['bash','-c',script,'fixture',str(tmp_path)],check=True)
    destination=tmp_path/m.ARM
    assert not native.exists()
    assert {x.name:(m.item(x),x.stat().st_ino) for x in destination.iterdir()}==before


def test_rgb_pooling_uses_residual_sums_and_target_norms():
    a=np.full((1,3),3.);b=np.ones((1,3))
    c=np.full((3,3),3.);d=np.full((3,3),2.)
    pooled=pool_scores([residual_sums(a,b),residual_sums(c,d)])
    assert (pooled['points'],pooled['scalars'])==(4,12)
    assert pooled['residual_squared_sum']==21 and pooled['target_squared_sum']==39
    assert pooled['RMSE']==pytest.approx(np.sqrt(21/12))
    assert pooled['relative_L2']==pytest.approx(np.sqrt(21/39))
    assert pooled['RMSE']!=pytest.approx(1.5)  # Per-camera averaging is incorrect.
    together=pool_scores([residual_sums(np.r_[a,c],np.r_[b,d])])
    assert together==pooled
    zero=pool_scores([residual_sums(np.ones((2,3)),np.zeros((2,3)))])
    assert zero['RMSE']==1 and zero['relative_L2'] is None


def test_pooled_interactions_preserve_cancellation_and_common_denominator():
    geometry=[np.array([[1.,0,0]]),np.array([[0.,2,0],[1.,1,1]])]
    material=[np.array([[-1.,1,0]]),np.array([[0.,-1,0],[0.,0,0]])]
    light=[np.array([[0.,-1,0]]),np.array([[0.,0,1],[-1.,0,0]])]
    pooled=pool_interactions([interaction_sums(g,a,l) for g,a,l in zip(geometry,material,light)])
    g,a,l=(np.concatenate(v) for v in (geometry,material,light))
    assert (pooled['points'],pooled['scalars'])==(3,9)
    assert pooled['L2_norm']['total']==pytest.approx(np.linalg.norm(g+a+l))
    assert pooled['L2_norm']['geometry']==pytest.approx(np.linalg.norm(g))
    assert pooled['material_light_cross_sum']==pytest.approx(2*np.sum(a*l))
    assert pooled['mean_cross']['geometry_material']==pytest.approx(2*np.sum(g*a)/9)
    assert pooled['squared_norm_closure']==pytest.approx(0,abs=1e-14)


def test_versioned_freeze_preserves_accepted_science():
    previous=m.read(m.ROOT/'docs/protocols/BELL_PRACTICAL_JOINT_GATE23_V1.freeze.json')
    current=m.read(m.ROOT/m.FREEZE)
    for key in ('data_files','geometry_admission','counts','splits','support','index_sha256','ambient_initial',
                'base_initial','initialization','trainer_sha256','compatibility_panel','third_missing',
                'lights','training_work','reference_work','held_work','compatibility_work','resources','steps','image','backend'):
        assert previous[key]==current[key],key
    assert {k:v for k,v in previous['recipe'].items() if k!='protocol'}=={
        k:v for k,v in current['recipe'].items() if k!='protocol'}
    assert previous['host_output']!=current['host_output'] and not Path(current['host_output']).exists()
