"""Blender-side paired capture. --check only changes camera and shader inputs in memory."""
import json
from pathlib import Path
import sys
import time

import bpy
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audits import sphere_blender as archive

DOC=ROOT/'docs/results/anisotropic_geometry/phase1/scene.json'


def verify(test,message):
    if not test:
        raise RuntimeError(message)


def jobs(plan):
    for seed,ids in [(0,range(1,101)),(1,plan['repeat_fitting_ids'])]:
        for i in ids:
            for arm in ('I','A'):
                yield i,arm,seed


def main():
    args=sys.argv[sys.argv.index('--')+1:]
    dry=args==['--check']
    frozen=ROOT/'docs/protocols/SPHERE_MATCHED_ACQUISITION_V1.freeze.json'
    plan=json.loads(frozen.read_bytes())
    verify(dry or args==[plan['output']],'Wrong destination')
    root=Path(plan['output'])
    if not dry:
        auth=json.loads((root/'authorization.json').read_bytes())
        verify(auth['execution']==plan and auth['freeze_sha256']==archive.sha(frozen)
               and all(archive.sha(ROOT/p)==sig for p,sig in plan['sources'].items()),'Authorization mismatch')
        (root/'started').touch(exist_ok=False)
    actual,_=archive.inspect()
    expected=json.loads(DOC.read_bytes())
    expected.pop('external_mesh')
    verify(json.loads(json.dumps(actual))==expected,'Scene reconstruction mismatch')
    scene=bpy.context.scene
    frames=json.loads(archive.CAMERAS.read_bytes())['frames']
    node=scene.objects['Cube'].active_material.node_tree.nodes['Principled BSDF']
    count=0
    for i,arm,seed in jobs(plan):
        error=archive.at(scene,i,np.array(frames[i-1]['transform_matrix']))
        node.inputs['Anisotropic'].default_value=float(arm=='A')
        scene.cycles.seed=seed
        bpy.context.view_layer.update()
        verify(node.inputs['Anisotropic'].default_value==float(arm=='A')
               and scene.cycles.seed==seed and scene.cycles.samples==4096,'Shader or sample drift')
        count+=1
        verify(count<=plan['work']['renders'],'Capture limit')
        if dry:
            continue
        path=root/'raw'/str(seed)/arm/f'{i}.png'
        verify(not path.exists(),'Reused destination')
        scene.render.filepath=str(path)
        start=time.monotonic()
        status=bpy.ops.render.render(write_still=True)
        verify(status=={'FINISHED'} and path.is_file(),'Missing capture')
        with (root/'receipt.jsonl').open('a') as stream:
            print(json.dumps(dict(camera=i,arm=arm,seed=seed,seconds=time.monotonic()-start,
                                  c2w_max_abs=error,sha256=archive.sha(path))),file=stream)
        verify(sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['limits']['bytes'],
               'Output limit reached')
    verify(count==plan['work']['renders'],'Incomplete capture inventory')
    print('checked',count,'captures',0 if dry else count)


if __name__=='__main__':
    main()
