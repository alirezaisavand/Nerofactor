"""Headless Blender 4.5 scene inspection and evaluated mesh export. No render operator."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import bpy
import numpy as np

BASE=Path('/home/isavand/paper')
ASSETS=BASE/'assets/sphere_original'
CAMERAS=BASE/'data/nerf_synthetic/sphere/transforms_train.json'
CYCLES=Path(bpy.app.binary_path).parent/'4.5/scripts/addons_core/cycles/source/kernel'
FILES=[ASSETS/name for name in ('sphere.blend1','photo_studio_01_4k.hdr','BlenderNeRF-main.zip')]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def props(obj,names):
    def plain(value):
        if isinstance(value,(int,float,str,bool)) or value is None:
            return value
        return list(value)
    return {name:plain(getattr(obj,name)) for name in names.split()}


def links(tree):
    return [[e.from_node.name,e.from_socket.name,e.to_node.name,e.to_socket.name] for e in tree.links]


def at(scene,i,pose):
    scene.frame_set(i)
    scene.camera.location=pose[:3,3]
    bpy.context.view_layer.update()
    error=float(abs(np.asarray(scene.camera.matrix_world)-pose).max())
    if error>2e-6:
        raise ValueError('Archived c2w mismatch')
    return error


def mesh(obj):
    evaluated=obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    m=evaluated.data
    m.calc_loop_triangles()
    assert np.array_equal(np.asarray(evaluated.matrix_world),np.eye(4))
    assert all(p.use_smooth and p.material_index==0 for p in m.polygons)
    return dict(vertices=np.asarray([v.co[:] for v in m.vertices],np.float64)/2,
                faces=np.asarray([t.vertices[:] for t in m.loop_triangles],np.int32),
                vertex_normals=np.asarray([v.normal[:] for v in m.vertices],np.float32),
                corner_normals=np.array([[m.corner_normals[j].vector[:] for j in t.loops]
                                         for t in m.loop_triangles],np.float32))


def inspect():
    scene=bpy.context.scene
    assert Path(bpy.data.filepath).resolve()==FILES[0]
    o=scene.objects['Cube']
    m=o.active_material
    node=m.node_tree.nodes['Principled BSDF']
    cam=scene.camera
    light=scene.objects['Light']
    world=scene.world.node_tree
    env=world.nodes['Environment Texture']
    image=env.image
    archived=image.filepath
    assert Path(archived).name==FILES[1].name and not image.packed_file
    image.filepath=str(FILES[1])
    image.reload()
    assert tuple(image.size)==(4096,2048) and image.has_data
    frames=json.loads(CAMERAS.read_bytes())
    poses=[np.asarray(f['transform_matrix']) for f in frames['frames']]
    original=np.asarray(cam.matrix_world)
    assert len(poses)==100 and scene.camera.data.angle_x==frames['camera_angle_x']
    sub,cast=o.modifiers
    assert sub.render_levels==sub.levels==5 and not scene.render.use_simplify
    assert all(x.show_render and x.show_viewport for x in o.modifiers)
    assert not o.animation_data and not o.data.animation_data and not bpy.data.actions
    assert scene.render.engine=='CYCLES' and not scene.use_nodes and not scene.render.film_transparent
    assert all(not x.is_linked for x in node.inputs)
    assert m.node_tree.nodes['Material Output'].inputs['Surface'].links[0].from_node==node
    assert node.inputs['Anisotropic'].default_value==1 and not cam.data.dof.use_dof
    assert not light.hide_render and not o.hide_render
    assert not scene.render.use_motion_blur and not scene.render.use_border
    assert not scene.cycles.shading_system and not scene.cycles.denoising_use_gpu
    constraint=cam.constraints[0]
    errors=[at(scene,i,p) for i,p in enumerate(poses,1)]
    data=mesh(o)
    # Prove the switch is valid and leaves the tessellation identical before any capture.
    node.inputs['Anisotropic'].default_value=0.
    at(scene,1,poses[0])
    iso=mesh(o)
    assert all(np.array_equal(iso[k],value) for k,value in data.items())
    node.inputs['Anisotropic'].default_value=1.
    x,f=data['vertices'],data['faces']
    a,b,c=x[f].transpose(1,0,2)
    face=np.cross(b-a,c-a)
    assert ((face*a).sum(1)>0).all()
    e=np.sort(f[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1)
    unique,counts=np.unique(e,axis=0,return_counts=True)
    assert (counts==2).all() and len(x)-len(unique)+len(f)==2
    kernels=[CYCLES/v for v in ('svm/closure.h','svm/geometry.h','geom/primitive.h','closure/bsdf_microfacet.h')]
    paths=FILES+[CAMERAS,Path(bpy.app.binary_path),*kernels]
    report=dict(hashes={str(p):sha(p) for p in paths},zip_revision=zipfile.ZipFile(FILES[2]).comment.decode(),
        blender=bpy.app.version_string,build=bpy.app.build_hash.decode(),file_version=bpy.data.version,
        objects=[dict(name=v.name,type=v.type,hide_render=v.hide_render) for v in scene.objects],
        base=dict(vertices=len(o.data.vertices),faces=len(o.data.polygons),matrix=np.asarray(o.matrix_world).tolist(),
                  texspace=list(o.data.texspace_size),uv_layers=list(o.data.uv_layers.keys())),
        subdivision=props(sub,'levels render_levels subdivision_type use_limit_surface quality'),
        cast=props(cast,'factor cast_type radius size use_radius_as_size use_x use_y use_z'),
        evaluated=dict(vertices=len(x),triangles=len(f),edges=len(unique),euler=2,
                       radius_min_median_max=np.percentile(np.linalg.norm(x,axis=1),[0,50,100]).tolist(),
                       axis_span=np.ptp(x,axis=0).tolist(),area=float(np.linalg.norm(face,axis=1).sum()/2),
                       normalization='world / 2',smooth=True,identical_I_A=True,
                       arrays={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in data.items()}),
        shader=dict(material=m.name,distribution=node.distribution,links=links(m.node_tree),
                    all_inputs_unlinked=True,values={i.name:props(i,'default_value')['default_value'] for i in node.inputs}),
        environment=dict(stored_path=archived,resolved=str(FILES[1]),size=list(image.size),
                         projection=env.projection,interpolation=env.interpolation,colorspace=image.colorspace_settings.name,
                         links=links(world),strength=world.nodes['Background'].inputs['Strength'].default_value),
        light=dict(**props(light.data,'type energy color shadow_soft_size use_nodes'),location=list(light.location)),
        camera=dict(name=cam.name,**props(cam.data,'lens type sensor_width sensor_height sensor_fit angle_x shift_x shift_y clip_start clip_end'),
                    target=constraint.target.name,track=constraint.track_axis,up=constraint.up_axis,
                    sphere_radius=scene['sphere_radius'],upper_views=scene['upper_views'],cos_nb_frames=scene['cos_nb_frames'],
                    stored_vs_first=float(abs(original-poses[0]).max()),c2w_max_abs=max(errors),verified=len(errors)),
        render=props(scene.render,'engine resolution_x resolution_y resolution_percentage pixel_aspect_x pixel_aspect_y film_transparent dither_intensity use_motion_blur'),
        cycles=props(scene.cycles,'device samples use_denoising denoiser denoising_input_passes denoising_use_gpu denoising_prefilter denoising_quality use_adaptive_sampling adaptive_threshold adaptive_min_samples seed use_animated_seed sampling_pattern max_bounces diffuse_bounces glossy_bounces transparent_max_bounces transmission_bounces sample_clamp_direct sample_clamp_indirect time_limit pixel_filter_type filter_width'),
        output=props(scene.render.image_settings,'file_format color_depth color_mode compression'),
        view=dict(display=scene.display_settings.display_device,**props(scene.view_settings,'view_transform look exposure gamma use_curve_mapping')))
    return report,data


if __name__=='__main__':
    path=Path(sys.argv[sys.argv.index('--')+1])
    report,data=inspect()
    if (path/'reference.npz').exists():
        with np.load(path/'reference.npz',allow_pickle=False) as saved:
            assert all(np.array_equal(saved[key],array) for key,array in data.items())
    else:
        with (path/'reference.npz').open('xb') as file:
            np.savez(file,**data)
    report['external_mesh']=dict(path=str(path/'reference.npz'),sha256=sha(path/'reference.npz'))
    with (path/'authenticated-scene.json').open('x') as file:
        json.dump(report,file,sort_keys=True,indent=2)
