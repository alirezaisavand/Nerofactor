"""Blender-side pose and material transport. --check performs zero renders."""
import hashlib
import json
from pathlib import Path
import sys
import time

import bpy
from mathutils import Matrix
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
FREEZE=ROOT/'docs/protocols/DONUT_GEOMETRY_ACQUISITION_V1.freeze.json'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def check(test,msg):
    if not test:
        raise RuntimeError(msg)


def main():
    args=sys.argv[sys.argv.index('--')+1:]
    f=json.loads(FREEZE.read_bytes())
    out=Path(f['output'])
    dry=args==['--check']
    check(dry or args==[str(out)],'Unknown capture arguments')
    if not dry:
        auth=json.loads((out/'authorization.json').read_bytes())
        check(auth['execution']==f and auth['freeze_sha256']==digest(FREEZE),'Detached render authorization')
        (out/'capture-started').touch(exist_ok=False)
    for asset in f['assets'].values():
        check(digest(asset['path'])==asset['identity']['sha256'],'Frozen asset changed')
    for path,item in f['sources'].items():
        check(digest(ROOT/path)==item['sha256'],'Frozen source changed')
    check(bpy.app.version==(4,5,16) and bpy.app.build_hash.decode()=='3f6797307da5'
          and not bpy.context.preferences.filepaths.use_scripts_auto_execute,'Wrong Blender runtime')
    bpy.ops.wm.open_mainfile(filepath=f['assets']['scene']['path'],load_ui=False,use_scripts=False)
    scene=bpy.context.scene
    camera=scene.camera
    frames=json.loads(Path(f['assets']['poses']['path']).read_bytes())
    source=json.loads((ROOT/'docs/results/donut_camera0_reproduction_v2/render-receipt.json').read_bytes())['physical_settings_before']
    check(scene.render.engine=='CYCLES' and (scene.render.resolution_x,scene.render.resolution_y,scene.render.resolution_percentage)==(1080,1080,100)
          and all(getattr(scene.cycles,k)==v for k,v in source['cycles'].items())
          and camera.name=='BlenderNeRF Camera' and scene.frame_current==1
          and camera.data.angle_x==frames['camera_angle_x']
          and np.array_equal(np.array(camera.matrix_world),np.array(frames['frames'][0]['transform_matrix'])),
          'Original cycles or camera mismatch')
    check(Path(bpy.path.abspath(bpy.data.images['university_workshop_4k.hdr'].filepath))==Path(f['assets']['hdr']['path'])
          and scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value==source['world_strength'],
          'HDR binding mismatch')
    light=scene.objects['Light']
    check(light.data.energy==source['light']['energy'] and light.data.shadow_soft_size==source['light']['radius']
          and list(light.data.color)==source['light']['color']
          and np.array_equal(np.array(light.matrix_world),np.array(source['light']['world'])),'Point emitter mismatch')
    check(scene.view_settings.view_transform==source['view']['view'] and scene.view_settings.look==source['view']['look']
          and scene.view_settings.exposure==source['view']['exposure'] and scene.view_settings.gamma==source['view']['gamma']
          and scene.display_settings.display_device=='sRGB' and scene.render.dither_intensity==source['render']['dither']
          and scene.render.image_settings.file_format=='PNG' and scene.render.image_settings.color_mode=='RGBA'
          and scene.render.image_settings.color_depth=='16' and not scene.render.film_transparent,'Image formation mismatch')
    torus=scene.objects['Torus.001']
    evaluated=torus.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh=evaluated.to_mesh()
    mesh.calc_loop_triangles()
    t=np.array([t.vertices[:] for t in mesh.loop_triangles],np.int32)
    world=np.array(evaluated.matrix_world,np.float64)
    v=.5*(np.array([v.co[:] for v in mesh.vertices],np.float64)@world[:3,:3].T+world[:3,3])
    evaluated.to_mesh_clear()
    with np.load(f['assets']['oracle']['path'],allow_pickle=False) as ref:
        check(np.array_equal(v,ref['vertices_native']) and np.array_equal(t,ref['triangles']),
              'Evaluated source mesh differs from registered reference')
    shader=torus.active_material.node_tree.nodes['Principled BSDF']
    values=lambda: {p.name:list(p.default_value) if hasattr(p.default_value,'__iter__') else p.default_value
                    for p in shader.inputs if hasattr(p,'default_value')}
    check(shader.distribution==source['distribution'] and values()==source['material_inputs'],'Material mismatch')
    tree=scene.node_tree
    composite=tree.nodes['Composite']; reroute=tree.nodes['Reroute']
    check(composite.inputs[0].links[0].from_node==reroute and reroute.inputs[0].links[0].from_node==tree.nodes['Render Layers'],
          'Original RGB path differs')
    for node in tree.nodes:
        if node.bl_idname=='CompositorNodeOutputFile':
            node.mute=True
    scene.render.threads_mode='FIXED'
    scene.render.threads=f['limits']['cpus']
    count=0
    error=0.
    for seed,ids in ((f['primary_seed'],range(1,101)),(f['repeat_seed'],f['repeats'])):
        scene.cycles.seed=seed
        for i in ids:
            matrix=np.array(frames['frames'][i-1]['transform_matrix'])
            camera.matrix_world=Matrix(matrix.tolist())
            bpy.context.view_layer.update()
            diff=float(np.max(abs(np.array(camera.matrix_world)-matrix)))
            error=max(error,diff)
            check(diff<=2e-6,'Archived pose did not survive assignment')
            for arm in ('I','A'):
                shader.inputs['Anisotropic'].default_value=f['arms'][arm]
                bpy.context.view_layer.update()
                check(values()==dict(source['material_inputs'],Anisotropic=f['arms'][arm]),'A second material input changed')
                count+=1
                check(count<=f['work']['renders'],'Render ceiling exceeded')
                if dry:
                    continue
                path=out/f'raw/{seed}/{arm}/{i}.png'
                path.parent.mkdir(parents=True,exist_ok=True)
                check(not path.exists(),'Render output already exists')
                scene.render.filepath=str(path)
                start=time.monotonic()
                with (out/'attempts.jsonl').open('a') as handle:
                    print(json.dumps(dict(camera=i,arm=arm,seed=seed)),file=handle)
                check(bpy.ops.render.render(write_still=True)=={'FINISHED'} and path.is_file(),'Cycles failed')
                with (out/'receipt.jsonl').open('a') as handle:
                    print(json.dumps(dict(camera=i,arm=arm,seed=seed,c2w_max_abs=diff,
                        seconds=time.monotonic()-start,file=dict(bytes=path.stat().st_size,sha256=digest(path)))),file=handle)
                check(sum(p.stat().st_size for p in out.rglob('*') if p.is_file())<f['limits']['output_bytes'],
                      'Render output ceiling')
    check(count==f['work']['renders'],'Incomplete capture inventory')
    print(json.dumps(dict(geometry_bit_exact=True,vertices=len(v),triangles=len(t),jobs=count,
                          max_camera_error=error,render_calls=0 if dry else count)))


if __name__=='__main__':
    main()
