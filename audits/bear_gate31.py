"""File-only Bear mask, calibration, and fixed-frame reference audit."""
import argparse
import ast
from contextlib import ExitStack
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.bell_nero_gate29 import check, item, read, write
from infrastructure.signatures import require
from infrastructure.stage_sources import ROOT

INVENTORY=ROOT/'docs/results/publication_gate281/preparation-v1/independent-objects.json'
OFFICIAL=Path('/home/isavand/paper/evidence/nero-stage1-source-WHGIj1rs')
GEOMETRY=ROOT/'scientific_sources/geometry_g'
MATERIAL=ROOT/'scientific_sources/material_a'
SIZE=(1024,768)
BAND=8


def data():
    return read(INVENTORY)['bear']


def paths(root,name):
    png=Path(name).with_suffix('.png')
    return root/'images_raw_1024'/name,root/'images_raw_1024/masks_train'/png,root/'train_masked'/png


def image_triplet(root,name,inventory):
    from PIL import Image
    with ExitStack() as stack:
        files=paths(root,name)
        pictures=[stack.enter_context(Image.open(check(p,inventory[k]))) for p,k in
                  zip(files,('raw_rgb','explicit_mask','composited_rgba'))]
        require([im.mode for im in pictures]==['RGB','L','RGBA'],'Unexpected Bear image mode')
        rgb,explicit,rgba=map(np.asarray,pictures)
        require(rgb.shape==(*SIZE,3) and explicit.shape==SIZE and rgba.shape==(*SIZE,4),
                'Unexpected Bear image resolution')
        require(np.isin(explicit,[0,255]).all() and np.isin(rgba[...,3],[0,255]).all(),
                'Unexpected soft mask or alpha')
    return rgb,explicit==255,rgba


def stats(explicit,alpha):
    from scipy.ndimage import distance_transform_edt,binary_erosion,label
    def boundary(m):
        return m^binary_erosion(m)
    b1,b2=boundary(explicit),boundary(alpha)
    d1,d2=distance_transform_edt(~b1),distance_transform_edt(~b2)
    band=np.minimum(d1,d2)<=BAND
    a_only=alpha&~explicit
    e_only=explicit&~alpha
    result=dict(explicit=int(explicit.sum()),alpha=int(alpha.sum()),both=int((explicit&alpha).sum()),
                explicit_only=int(e_only.sum()),alpha_only=int(a_only.sum()),
                explicit_only_band=int((e_only&band).sum()),alpha_only_band=int((a_only&band).sum()),
                alpha_only_inside_alpha_beyond_both_edges=int((a_only&~band).sum()),
                explicit_only_beyond_both_edges=int((e_only&~band).sum()),
                IoU=float((explicit&alpha).sum()/(explicit|alpha).sum()),
                boundary_agreement={'explicit_inside_8px_of_alpha':float((d2[b1]<=BAND).mean()),
                                    'alpha_inside_8px_of_explicit':float((d1[b2]<=BAND).mean())})
    for name,m in [('explicit',explicit),('alpha',alpha)]:
        y,x=np.nonzero(m)
        cc,n=label(m,structure=np.ones((3,3),int))
        weights=np.bincount(cc[m],minlength=n+1)[1:]
        result[name+'_bounds']=[int(x.min()),int(y.min()),int(x.max()),int(y.max())]
        result[name+'_center']=[float(x.mean()),float(y.mean())]
        result[name+'_components']=int(n)
        result[name+'_largest_component_fraction']=float(weights.max()/len(y))
        result[name+'_touches_image_border']=bool(x.min()==0 or x.max()==SIZE[1]-1 or y.min()==0 or y.max()==SIZE[0]-1)
    return result


def silhouette_tiles(rgb,e,a,full=False):
    from PIL import Image
    from scipy.ndimage import binary_dilation,binary_erosion
    contour=rgb.copy()
    contour[binary_dilation(e)^binary_erosion(e)]=[249,190,20]
    contour[binary_dilation(a)^binary_erosion(a)]=[40,233,249]
    diff=(rgb.astype(np.float32)*.40).astype(np.uint8)
    diff[e&~a]=[249,190,20]
    diff[a&~e]=[40,233,249]
    y,x=np.nonzero(e|a)
    box=max(0,x.min()-24),max(0,y.min()-24),min(SIZE[1],x.max()+25),min(SIZE[0],y.max()+25)
    return [Image.fromarray(v) if full else Image.fromarray(v).crop(box) for v in (rgb,contour,diff)]


def masks(out):
    """Hash and open only the 86 fitting RGB/mask triplets."""
    from PIL import Image,ImageDraw
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    f=data();root=Path(f['root'])
    names=[c for c,_ in f['split']['train']]
    require(len(names)==len(set(names))==86,'Unexpected Bear fitting partition')
    panel=set(np.linspace(0,len(names)-1,8,dtype=int))
    figures={}
    rows={}
    # Contact sheets retain all fitting views with full raster context.
    for i,n in enumerate(names):
        rgb,e,rgba=image_triplet(root,n,f['views'][n])
        a=rgba[...,3]==255
        row=stats(e,a)
        delta=np.abs(rgb.astype(np.int16)-rgba[...,:3])
        row.update(alpha_foreground_RGB_MAE=float(delta[a].mean()),
                   alpha_foreground_RGB_p95=float(np.quantile(delta[a],.95)),
                   alpha_foreground_fraction_channels_abs_gt_8=float((delta[a]>8).mean()),
                   alpha_background_nonzero_RGB=int(np.any(rgba[...,:3][~a]!=0,axis=1).sum()))
        rows[n]=row
        page=i//18
        if page not in figures:
            figures[page]=Image.new('RGB',(1212,900),'white')
        canv=figures[page]
        y,x=divmod(i%18,6)
        im=silhouette_tiles(rgb,e,a,full=True)[1]
        im.thumbnail((198,275))
        canv.paste(im,(x*202+(202-im.width)//2,y*300+18))
        ImageDraw.Draw(canv).text((x*202+5,y*300+4),n,fill='black')
        if i in panel:
            figures.setdefault('panel',{})[n]=silhouette_tiles(rgb,e,a)
    fig,axes=plt.subplots(4,6,figsize=(11,11.8),constrained_layout=True)
    for j,(name,tiles) in enumerate(figures.pop('panel').items()):
        y,x=divmod(j,2);axes[y,x*3].set_ylabel(name,fontsize=9)
        for ax,tile in zip(axes[y,x*3:x*3+3],tiles):
            ax.imshow(tile,interpolation='nearest')
            ax.set_xticks([]);ax.set_yticks([])
            for spine in ax.spines.values():spine.set_visible(False)
    for page,im in figures.items():
        im.save(out/f'fitting-contact-{page+1}.jpg',quality=85)
    for col in (0,3):
        for ax,title in zip(axes[0,col:col+3],('Fitting RGB','Mask outlines','Mask disagreement')):
            ax.set_title(title,fontsize=9)
    fig.suptitle('Bear fitting masks · explicit (gold), RGBA alpha (cyan)',fontsize=13)
    fig.savefig(out/'mask-overlays.pdf',dpi=144)
    plt.close(fig)
    keys=('explicit','alpha','both','explicit_only','alpha_only','explicit_only_band','alpha_only_band',
          'alpha_only_inside_alpha_beyond_both_edges','explicit_only_beyond_both_edges')
    totals={k:sum(v[k] for v in rows.values()) for k in keys}
    write(out/'mask-audit.json',dict(fitting_views=len(names),boundary_band_pixels=BAND,
        fixed_panel=[names[i] for i in sorted(panel)],totals=totals,cameras=rows))


def load_normalizer(path):
    """Execute only the original NumPy normalization definitions."""
    import plyfile
    tree=ast.parse(path.read_text())
    cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='GlossyRealDatabase')
    names={'_normalize','_load_point_cloud','_compute_rotation'}
    keep=[n for n in cls.body if getattr(n,'name',None) in names or
          (isinstance(n,ast.Assign) and [t.id for t in n.targets]==['meta_info'])]
    require(len(keep)==4,'Unexpected pinned real normalization functions')
    cls=ast.ClassDef(name='Normalize',bases=[],keywords=[],body=keep,decorator_list=[])
    scope=dict(np=np,plyfile=plyfile)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[])),str(path),'exec'),scope)
    return scope['Normalize']()


def calibration(out):
    from colmap.read_write_model import read_cameras_binary,read_images_binary,read_points3d_binary
    f=data();root=Path(f['root']);sparse=root/'colmap/sparse/0'
    files={name:check(sparse/name,identity) for name,identity in f['calibration'].items()}
    cloud=check(Path(f['normalization_support']['path']),{k:f['normalization_support'][k] for k in ('sha256','bytes')})
    cameras=read_cameras_binary(files['cameras.bin']);images=read_images_binary(files['images.bin'])
    ids=sorted(images,key=lambda k:images[k].name)
    require(len(cameras)==1 and all(im.camera_id==1 for im in images.values()),'Expected Bear single-camera model')
    cam=cameras[1]
    check_split=[[images[i].name,i] for i in ids]
    require((cam.model,cam.width,cam.height)==('SIMPLE_PINHOLE',2736,3648)
            and all(check_split[i-1]==[n,i] for values in f['split'].values() for n,i in values)
            and len(ids)==sum(map(len,f['split'].values()))==97,'Detached Bear split or calibration')
    raw={i:np.concatenate([images[i].qvec2rotmat(),images[i].tvec[:,None]],axis=1).astype(np.float32) for i in ids}
    dirs=[OFFICIAL,GEOMETRY,MATERIAL];norms=[]
    for d in dirs:
        model=load_normalizer(d/'dataset/database.py')
        model.object_name='bear';model.root=str(root);model.poses={i:v.copy() for i,v in raw.items()}
        model._normalize()
        norms.append(model)
    m=norms[0]
    require(all(np.array_equal(n.ref_points,m.ref_points) and all(np.array_equal(n.poses[i],m.poses[i]) for i in ids)
                for n in norms),'Real normalization differs across pinned methods')
    assert abs(np.linalg.det(m.R_rect)-1)<2e-7
    source_ratio=1024/3648
    fo,x,y=cam.params
    Kraw=np.array([[fo,0,x],[0,fo,y],[0,0,1]],np.float32)
    K=np.diag([source_ratio,source_ratio,1])@Kraw
    points_path=sparse/'points3D.bin'
    track_id=item(points_path)
    points=read_points3d_binary(points_path)
    before,after,xy=[],[],[]
    for i in ids:
        img=images[i]
        eligible=np.flatnonzero(img.point3D_ids>=0)
        rows=eligible[np.linspace(0,len(eligible)-1,min(len(eligible),256),dtype=int)]
        X=np.stack([points[k].xyz for k in img.point3D_ids[rows]])
        world=(X+m.offset_rect)*m.scale_rect@m.R_rect.T
        def project(v,pose,k):
            z=(v@pose[:,:3].T+pose[:,3])@k.T
            require((z[:,2]>0).all(),'Registered COLMAP witness behind its camera')
            return z[:,:2]/z[:,2:3]
        before.append(source_ratio*project(X,raw[i],Kraw))
        after.append(project(world,m.poses[i],K))
        xy.append(img.xys[rows]*source_ratio)
    before,after,xy=map(np.concatenate,(before,after,xy))
    centers=np.stack([-m.poses[i][:,:3].T@m.poses[i][:,3] for i in ids])
    if out is not None:
        for role,inventory in f['split'].items():
            cids=[i for c,i in inventory]
            np.savez_compressed(out/f'calibration-{role}.npz',camera_ids=np.asarray(cids,dtype=np.int64),
                 filenames=np.asarray([c for c,_ in inventory]),pose=np.stack([m.poses[i] for i in cids]),
                 K=np.repeat(K[None],len(cids),axis=0))
        write(out/'calibration-audit.json',dict(source_model='SIMPLE_PINHOLE',all_registered_views=len(images),
              original_wh=[cam.width,cam.height],processed_wh=list(SIZE[::-1]),scale_both_axes=source_ratio,
              original_intrinsics=Kraw.tolist(),processed_intrinsics=K.tolist(),normalized_camera_center_bounds=
              [centers.min(0).tolist(),centers.max(0).tolist()],consumer_equivalence='exact numeric equality',
              original_to_normalized=dict(rotation_world_to_bear=m.R_rect.tolist(),offset_before_scale=m.offset_rect.tolist(),
                 scale=m.scale_rect),num_track_witnesses=len(xy),track_file=track_id,
              projected_normalization_max_abs_px=float(abs(before-after).max()),
              archive_track_reprojection_p50_p95_px=np.quantile(np.linalg.norm(after-xy,axis=1),[.5,.95]).tolist(),
              roles={role:len(inv) for role,inv in f['split'].items()},camera_cache_loaded=False,
              source_hashes={str(d/'dataset/database.py'):item(d/'dataset/database.py') for d in dirs},
              normalization_cloud=item(cloud)))
    return m.ref_points


def reference(out):
    """The fixed archive coordinate hypothesis uses the identity transform."""
    from plyfile import PlyData
    from scipy.spatial import cKDTree
    f=data()
    ref=f['aligned_reference_evaluation_only']
    p=check(Path(ref['path']),{k:ref[k] for k in ('bytes','sha256')})
    ply=PlyData.read(p)
    v=np.stack([ply['vertex'][k] for k in ('x','y','z')],axis=-1)
    faces=np.stack(ply['face']['vertex_indices'])
    require(np.isfinite(v).all() and faces.shape[1]==3 and (faces>=0).all() and (faces<len(v)).all(),
            'Invalid archived Bear scan arrays')
    a,b,c=(v[faces[:,j]] for j in range(3))
    cross=np.cross(b-a,c-a)
    deg=int((np.linalg.norm(cross,axis=1)==0).sum())
    vf=v.astype(np.float32)
    a,b,c=(vf[faces[:,j]].astype(float) for j in range(3))
    deg32=int(np.all(np.cross(b-a,c-a)==0,axis=1).sum())
    edges=np.concatenate([np.sort(faces[:,[j,(j+1)%3]],axis=1) for j in range(3)])
    keys=edges[:,0].astype(np.uint64)*np.uint64(len(v))+edges[:,1]
    _,counts=np.unique(keys,return_counts=True)
    used=np.unique(faces)
    surface=v[used]
    radius=np.linalg.norm(v,axis=1)
    cloud=calibration(None)
    # Diagnostic only. Nearest distances to registered SfM points do not
    # establish scan accuracy or constitute an alignment algorithm.
    dist=cKDTree(surface).query(cloud,k=1,workers=4)[0]
    reverse=cKDTree(cloud).query(surface[::32],k=1,workers=4)[0]
    write(out/'reference-audit.json',dict(reference=item(p),vertices=len(v),triangles=len(faces),
        finite=True,zero_area_FP64=deg,zero_area_FP32=deg32,bounds=[v.min(0).tolist(),v.max(0).tolist()],
        max_radius=float(radius.max()),referenced_vertices=len(used),
        unreferenced_vertices=len(v)-len(used),unreferenced_outside_domain=int((radius>1).sum()-(radius[used]>1).sum()),
        referenced_outside_domain=int((radius[used]>1).sum()),max_referenced_radius=float(radius[used].max()),
        surface_bounds=[surface.min(0).tolist(),surface.max(0).tolist()],boundary_edges=int((counts==1).sum()),
        nonmanifold_edges=int((counts>2).sum()),winding_volume_integral=float((v[faces[:,0]]*cross).sum()/6),
        triangle_area_fraction_with_any_vertex_outside_domain=float(
            np.linalg.norm(cross,axis=1)[(np.linalg.norm(v,axis=1)>1)[faces].any(1)].sum()
            /np.linalg.norm(cross,axis=1).sum()),
        global_outward_orientation_authenticated=False,archive_to_normalized_transform='identity',fitted_transform=False,
        fixed_coordinate_witness=dict(cloud_points=len(cloud),cloud_bounds=[cloud.min(0).tolist(),cloud.max(0).tolist()],
             cloud_to_fixed_scan_vertex_p05_p50_p95=np.quantile(dist,[.05,.5,.95]).tolist(),
             fixed_scan_sample_to_cloud_p05_p50_p95=np.quantile(reverse,[.05,.5,.95]).tolist()),
        source_scan_registration_log_available=False))


def alignment(out):
    """Bounded fixed-identity silhouette witness on fitting photos only."""
    import open3d as o3
    from PIL import Image
    from audits.bell_calibration_e11 import rays
    f=data()
    camera_path=out/'calibration-train.npz'
    with np.load(camera_path,allow_pickle=False) as source:
        ids,names,poses,calibs=(source[k] for k in ('camera_ids','filenames','pose','K'))
    require([[str(name),int(i)] for name,i in zip(names,ids)]==f['split']['train'],
            'Expected isolated fitting calibration only')
    p=f['aligned_reference_evaluation_only']
    mesh=check(Path(p['path']),{k:p[k] for k in ('sha256','bytes')})
    a=o3.io.read_triangle_mesh(str(mesh))
    scene=o3.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3.t.geometry.TriangleMesh.from_legacy(a))
    # The same eight fitting ordinals as the mask audit. Test declared identity,
    # with no search over pose, transform, masks, thresholds or camera subsets.
    cases=np.linspace(0,len(ids)-1,8,dtype=int)
    h,w=SIZE[0]//4,SIZE[1]//4
    def center(mask):
        return np.column_stack(np.nonzero(mask.reshape(h,w))).mean(0)
    def counts(a,b):
        return dict(IoU=float((a&b).sum()/(a|b).sum()),both=int((a&b).sum()),
                    reference_only=int((a&~b).sum()),alpha_only=int((b&~a).sum()))
    records={}
    for j in cases:
        o,d=rays(poses[j],np.diag([.25,.25,1])@calibs[j],h,w)
        captured=scene.cast_rays(o3.core.Tensor(np.c_[o,d].astype(np.float32)),nthreads=4)
        depth=captured['t_hit'].numpy()
        hit=np.isfinite(depth)&(depth>0)
        normal=captured['primitive_normals'].numpy()
        inside=hit.copy()
        inside[hit]=np.linalg.norm(o[hit]+d[hit]*depth[hit,None],axis=1)<=1
        with Image.open(check(paths(Path(f['root']),str(names[j]))[2],
                              f['views'][names[j]]['composited_rgba'])) as img:
            alpha=(np.asarray(img.getchannel('A'))[2::4,2::4]==255).ravel()
        c=counts(hit,alpha)
        c.update(fitting_id=int(ids[j]),hit_count=int(hit.sum()),alpha_count=int(alpha.sum()),
                 center_difference_pixels=float(np.linalg.norm(center(hit)-center(alpha))),
                 support_inside_unit_sphere=counts(inside,alpha),hits_outside_unit_sphere=int((hit&~inside).sum()),
                 raw_front_facing_fraction=float(np.mean(np.sum(normal[hit]*d[hit],axis=1)<0)))
        records[str(names[j])]=c
    policy=dict(minimum_IoU_all_fixed_views=.90,maximum_center_difference_pixels_all_fixed_views=5)
    write(out/'alignment-witness.json',dict(status='fixed_coordinate_check_only',transform='identity',frame='normalized NeRO world',
         camera_scope='eight fixed fitting views',runtime='CPU Open3D',version=o3.__version__,
         size_wh=[w,h],primary_rays=len(cases)*h*w,policy=policy,records=records,
         silhouette_plausible=all(v['IoU']>=.90 and v['center_difference_pixels']<=5 for v in records.values())))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('masks','calibration','reference','alignment'))
    parser.add_argument('output',type=Path)
    a=parser.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    globals()[a.phase](a.output)


if __name__=='__main__':
    main()
