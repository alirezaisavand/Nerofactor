"""Blender-side Stage-II scene-linear capture with a zero-forward dry mode."""
import json
import math
from pathlib import Path
import sys
from time import monotonic

import bpy
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audits import sphere_blender as archive

PASS_NAMES={'combined':'Image','diffuse_color':'DiffCol','diffuse_direct':'DiffDir',
            'diffuse_indirect':'DiffInd','glossy_color':'GlossCol','glossy_direct':'GlossDir',
            'glossy_indirect':'GlossInd','environment':'Env','depth':'Depth','normal':'Normal'}


def setup(scene):
    view=bpy.context.view_layer
    for suffix in ('diffuse_color','diffuse_direct','diffuse_indirect','glossy_color','glossy_direct',
                   'glossy_indirect','environment','z','normal'):
        setattr(view,'use_pass_'+suffix,True)
    scene.use_nodes=True
    tree=scene.node_tree
    tree.nodes.clear()
    passes=tree.nodes.new('CompositorNodeRLayers')
    composite=tree.nodes.new('CompositorNodeComposite')
    tree.links.new(passes.outputs['Image'],composite.inputs[0])
    output=tree.nodes.new('CompositorNodeOutputFile')
    output.format.file_format='OPEN_EXR'
    output.format.color_depth='32'
    output.format.color_mode='RGBA'
    output.format.exr_codec='ZIP'
    output.file_slots.clear()
    for name,port in PASS_NAMES.items():
        assert port in passes.outputs and passes.outputs[port].enabled, (name,port)
        output.file_slots.new(name)
        slot=output.file_slots[-1]
        slot.path=name+'-'
        slot.save_as_render=False
        tree.links.new(passes.outputs[port],output.inputs[name])
    return output


def main():
    args=sys.argv[sys.argv.index('--')+1:]
    dry=args==['--check']
    actual,_=archive.inspect()
    expected=json.loads((ROOT/'docs/results/anisotropic_geometry/phase1/scene.json').read_text())
    expected.pop('external_mesh')
    assert json.loads(json.dumps(actual))==expected,'Detached Sphere Blender asset'
    scene=bpy.context.scene
    output=setup(scene)
    env=scene.world.node_tree.nodes['Environment Texture']
    point=scene.objects['Light']
    location=tuple(point.location)
    original_mapping=tuple(env.texture_mapping.rotation)
    assert original_mapping==(0.,0.,0.), 'Unexpected environment mapping'
    frames=json.loads(archive.CAMERAS.read_text())['frames']
    if dry:
        schedule=[(1,'original',0),(10,'rotated',0)]
    else:
        root=Path(args[0])
        plan=json.loads((root/'freeze.json').read_text())
        auth=json.loads((root/'authorization.json').read_text())
        assert args==[plan['output']] and auth['execution']==plan
        assert auth['freeze_sha256']==archive.sha(root/'freeze.json')
        assert all(archive.sha(ROOT/name)==item['sha256'] for name,item in plan['source_versions'].items())
        (root/'started').touch(exist_ok=False)
        schedule=plan['jobs']
    for i,light,seed in schedule:
        error=archive.at(scene,i,np.asarray(frames[i-1]['transform_matrix']))
        assert light in ('original','rotated') and seed in (0,1)
        env.texture_mapping.rotation[2]=-math.pi/2 if light=='rotated' else 0.
        point.location=(-location[1],location[0],location[2]) if light=='rotated' else location
        scene.cycles.seed=seed
        assert scene.cycles.device=='CPU' and scene.cycles.samples==4096
        if dry:
            continue
        destination=root/light/str(seed)/f'{i:04}'
        destination.mkdir(parents=True)
        output.base_path=str(destination)
        scene.render.filepath=str(destination/'agx.png')
        start=monotonic()
        assert bpy.ops.render.render(write_still=True)=={'FINISHED'}
        expected_files={'agx.png',*(name+f'-{i:04}.exr' for name in PASS_NAMES)}
        assert {p.name for p in destination.iterdir()}==expected_files,'EXR pass inventory differs'
        row=dict(camera=i,light=light,seed=seed,seconds=monotonic()-start,c2w_max_abs=error,
                 files={p.name:dict(bytes=p.stat().st_size,sha256=archive.sha(p)) for p in sorted(destination.iterdir())})
        with (root/'receipt.jsonl').open('a') as stream:
            print(json.dumps(row),file=stream)
        assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<=plan['limits']['output_bytes']
    print('Stage II capture jobs checked' if dry else 'Stage II captures complete',len(schedule))


if __name__=='__main__':
    main()
