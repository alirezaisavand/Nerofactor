"""Pinned official loader and camera-prefix arithmetic with unsigned color ramps."""
import abc
import hashlib
import json
from pathlib import Path
import random
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import torch
import yaml

from experiments import sphere_nero as n
from infrastructure.signatures import SignatureError
from scientific_variants.geometry_appearance_gate27 import source_definitions

OFFICIAL = Path('/home/isavand/paper/evidence/nero-stage1-source-WHGIj1rs')
g = n.parent.g
pair = n.pair


def fixture():
    assert subprocess.check_output(['git','-C',str(OFFICIAL),'rev-parse','HEAD']).decode().strip()==g.PIN
    src=json.loads((g.ROOT/g.FREEZE).read_text())
    for name in ('network/renderer.py','dataset/database.py','utils/base_utils.py',g.CONFIG):
        g.check(OFFICIAL/name,src['mounted_official'][name])
    cfgs=[n.configuration(yaml.safe_load((OFFICIAL/g.CONFIG).read_text()),arm) for arm in ('N-I','N-A')]
    assert {k for k in cfgs[0] if cfgs[0][k]!=cfgs[1][k]}=={'name'}
    db=source_definitions(OFFICIAL/'dataset/database.py',{'BaseDatabase','GlossySyntheticDatabase'},
                          dict(abc=abc,np=np,imread=lambda p: np.asarray(Image.open(p))))
    db.random=random.Random()
    color=source_definitions(OFFICIAL/'utils/base_utils.py',{'color_map_forward'},dict(np=np))
    r=source_definitions(OFFICIAL/'network/renderer.py',
                         {'build_imgs_info','NeROShapeRenderer','imgs_info_to_torch'},
                         dict(np=np,torch=torch,nn=torch.nn,F=torch.nn.functional,
                              BaseDatabase=db.BaseDatabase,color_map_forward=color.color_map_forward))
    data=SimpleNamespace()
    for mod in (r,data):
        mod.parse_database_name=mod.get_database_split=None
    net=object.__new__(r.NeROShapeRenderer)
    net.cfg=net.default_cfg.copy()
    runner=n.trainer().__globals__
    with tempfile.TemporaryDirectory() as folder, n.parent.bind_human_coordinates(type(net)) as original:
        root=Path(folder).resolve()
        (root/'sphere').mkdir()
        (root/'cameras.json').write_bytes(pair.camera_bytes())
        for i in pair.FIT+pair.VAL:
            arr=np.zeros((pair.SIZE,pair.SIZE,3),np.uint8)
            arr[...,0]=i
            arr[...,1:]=np.indices(arr.shape[:2]).transpose(1,2,0)%256
            Image.fromarray(arr).save(root/'sphere'/f'{i}.png')
        files={str(p.relative_to(root)):g.item(p) for p in root.rglob('*') if p.is_file()}

        def validate():
            return n.validate(root,files,n.SPLIT,files['cameras.json']['sha256'])
        cameras=validate()
        with n.bind(db,r,data,root,cameras,n.SPLIT) as acquisition:
            ds=r.parse_database_name('syn/sphere',root)
            ids,val=data.get_database_split(ds)
            assert (ids,val)==r.get_database_split(ds)
            net.train_ids=ids
            for group in (ids,val):
                info=r.imgs_info_to_torch(r.build_imgs_info(ds,group))
                assert set(info)=={'imgs','Ks','poses'}
                y,x=np.divmod(n.PIXELS,pair.SIZE)
                assert torch.equal(info['imgs'][:,0,0,0],torch.tensor(list(map(int,group)))/255)
                assert np.array_equal(np.rint(info['imgs'][0,1:,y,x].numpy()*255),[y%256,x%256])
                if group==ids:
                    net.train_imgs_info=info
                    net.train_poses=info['poses']
            assert acquisition.data_reads==n.ACCESS and acquisition.split_calls==2
            with acquisition.visiting('train'):
                for get,cam in [(ds.get_image,'10'),(ds.get_image,'5'),(ds.get_depth,'1'),(ds.get_mask,'1')]:
                    with unittest.TestCase().assertRaises(SignatureError):
                        get(cam)
            for offset in (0,n.VAL_RAYS):
                for j in range(0,n.VAL_RAYS,512):
                    assert n.chunk('validation',dict(ray_counts=dict(validation=offset+j)))==min(512,n.VAL_RAYS-j)
            prefix=n.camera_witness(net,cameras,n.SPLIT,torch)
            policy=src['camera_witness']
            policy.update(fitting_pose_rows=len(ids),pixels=n.PIXELS,constructed_ray_rows=len(ids)*pair.SIZE**2)
            witness=runner['batched_camera_witness'](net,original,torch,policy)
        (root/'depth').touch()
        with unittest.TestCase().assertRaises(ValueError):
            validate()
    frames=json.loads(pair.SOURCE.read_bytes())['frames']
    error=np.zeros(2)
    for i,p,k in pair.calibration():
        m=np.asarray(frames[i-1]['transform_matrix'])
        y,x=np.divmod(n.PIXELS,pair.SIZE)
        a,b=pair.primary(p,k,np.array(n.PIXELS))
        direct=np.stack((x+.5-pair.SIZE/2,pair.SIZE/2-y-.5,np.full_like(x,-k[0,0],dtype=float)),1)@m[:3,:3].T
        direct/=np.linalg.norm(direct,axis=1,keepdims=True)
        error=np.maximum(error,[abs(a-m[:3,3]/2).max(),abs(b-direct).max()])
    assert error[0]<3e-6 and error[1]<2e-6
    return dict(validation_rays=n.VAL_RAYS,last_chunk=n.VAL_RAYS%512,configuration=cfgs,
                renderer_sha256=pair.digest(OFFICIAL/'network/renderer.py'),
                pin=g.PIN,access=acquisition.data_reads,matched_camera_bytes=hashlib.sha256(
                    pair.camera_bytes()).hexdigest(),rejected=['held','validation during fit','mask','depth','extra file'],
                blender_max_abs_origin_direction=error.tolist(),cpu_witness=prefix,batched=witness,
                retained=list(n.RETAIN)+[300000])


def test_transport():
    fixture()


def test_capture_transport():
    """A constant PNG fixture must pass file checks but fail the contrast screen."""
    from unittest.mock import patch
    from experiments import acquire_sphere_pair as reader
    f=reader.proposal()
    assert f==json.loads(reader.FREEZE.read_bytes())
    with tempfile.TemporaryDirectory() as folder, patch.object(reader,'OUTPUT',Path(folder)):
        path=Path(folder)
        ramp=path/'input.png'
        Image.new('RGBA',(pair.SIZE,pair.SIZE),(41,65,89,255)).save(ramp)
        sha=pair.digest(ramp)
        with (path/'receipt.jsonl').open('w') as stream:
            for seed,ids in [(0,pair.ALL),(1,f['repeat_fitting_ids'])]:
                for arm in f['arms']:
                    parent=path/'raw'/str(seed)/arm
                    parent.mkdir(parents=True)
                    for i in ids:
                        (parent/f'{i}.png').hardlink_to(ramp)
                        print(json.dumps(dict(arm=arm,seed=seed,camera=i,sha256=sha,seconds=0)),file=stream)
        reader.analyze(f)
        seal=json.loads((path/'seal.json').read_bytes())
        assert not seal['contrast_screen']
        for arm in f['arms']:
            training=path/'training'/arm
            files={str(p.relative_to(training)):g.item(p) for p in training.rglob('*') if p.is_file()}
            assert len(n.validate(training,files,n.SPLIT,f['camera_bytes']))==90


if __name__=='__main__':
    print(json.dumps(fixture(),indent=2,sort_keys=True))
