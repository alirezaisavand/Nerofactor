"""Stage approved Bear RGB and exact binary alpha without original loader caches."""
import argparse
from contextlib import contextmanager,ExitStack
from pathlib import Path
from shutil import copyfile
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from audits.bear_gate31 import SIZE, data, paths
from benchmarks.bell_nero_gate29 import check, item, read, write
from infrastructure.signatures import require

NAME='real/bear/raw_1024'
TRAIN_ROLES=('train','validation')
MASK_POLICY='published-RGBA-alpha-255-entire-bear-and-tray'
CAL_KEYS={'camera_ids','filenames','pose','K'}
FREEZE='docs/protocols/BEAR_PRACTICAL_GATE31_V1.freeze.json'


def inventory(roles,split):
    return {f'{role}/calibration.npz' for role in roles}|{
        relative for role in roles for camera,_ in split[role]
        for relative in (f'{role}/rgb/{camera}',f"{role}/mask/{Path(camera).with_suffix('.png')}")}


def staged_members(root,files,roles,split):
    wanted=inventory(roles,split)
    require(set(files)==wanted and {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}==wanted
            and not any(p.is_symlink() for p in root.rglob('*')),'Unexpected files in staged Bear acquisition')
    for p,identity in files.items():
        check(root/p,identity)
    return load_calibration(root,roles,split)


def load_calibration(root,roles,split):
    cameras={}
    for role in roles:
        with np.load(root/role/'calibration.npz',allow_pickle=False) as src:
            require(set(src.files)==CAL_KEYS,'Unexpected calibration data')
            ids,names,pose,k=(src[x] for x in ('camera_ids','filenames','pose','K'))
        require(list(zip(names.tolist(),ids.tolist()))==[tuple(a) for a in split[role]] and
                pose.shape==(len(ids),3,4) and k.shape==(len(ids),3,3) and
                np.isfinite(pose).all() and np.isfinite(k).all(),'Detached or invalid Bear calibration')
        cameras.update({str(c):(p,K) for c,p,K in zip(names,pose,k)})
    return cameras


def stage(root,calibration,admitted,roles):
    """Copy accepted JPEG bytes and extract alpha. Separate each role's filesystem."""
    source=Path(admitted['root'])
    split=admitted['split']
    require(roles in (TRAIN_ROLES,('train',),('held_view_nvs',)),'Explicit role group required')
    root.mkdir(parents=False)
    for role in roles:
        (root/role/'rgb').mkdir(parents=True)
        (root/role/'mask').mkdir()
        copyfile(calibration/f'calibration-{role}.npz',root/role/'calibration.npz')
        for n,_ in split[role]:
            rgb,_,rgba=paths(source,n)
            spec=admitted['views'][n]
            copyfile(check(rgb,spec['raw_rgb']),root/role/'rgb'/n)
            with Image.open(check(rgba,spec['composited_rgba'])) as im:
                require(im.mode=='RGBA' and im.size==SIZE[::-1],'Bear alpha format changed')
                alpha=im.getchannel('A')
                require(alpha.getextrema()==(0,255) and len(alpha.getcolors(maxcolors=256))==2,
                        'Bear alpha is no longer exact binary')
                alpha.save(root/role/'mask'/Path(n).with_suffix('.png'))
    files={p:item(root/p) for p in sorted(inventory(roles,split))}
    staged_members(root,files,roles,split)
    return files


class ImageAcquisition:
    """Legacy G database surface backed solely by the isolated role files."""
    def __init__(self,root,cameras,split):
        self.root=root
        self.cameras=cameras
        self.split=split
        self.scope=None
        self.data_reads={}
        self.split_calls=0

    @contextmanager
    def visiting(self,role):
        require(self.scope is None and role in TRAIN_ROLES,'Only fitting and validation scopes are available')
        self.scope=role
        try:
            yield
        finally:
            self.scope=None

    def access(self,key,camera):
        role=self.scope
        require(role in TRAIN_ROLES and camera in self.cameras and
                camera in [c for c,_ in self.split[role]] and (key!='depth' or role=='validation'),
                'Unscoped, held or foreign Bear input read')
        counts=self.data_reads.setdefault(role,{})
        counts[key]=counts.get(key,0)+1
        return Path(self.root)/role

    @contextmanager
    def bound(self,database,renderer,train_dataset):
        a=self

        class RealViews(database.BaseDatabase):
            def get_img_ids(self):
                require(a.scope in TRAIN_ROLES,'Unscoped Bear inventory read')
                return [n for n,_ in a.split[a.scope]]

            def get_image(self,c):
                root=a.access('rgb',c)
                with Image.open(root/'rgb'/c) as im:
                    return np.array(im,dtype=np.uint8)

            def get_mask(self,c):
                root=a.access('mask',c)
                with Image.open(root/'mask'/Path(c).with_suffix('.png')) as im:
                    return np.asarray(im)==255

            def get_K(self,c):
                a.access('K',c)
                return a.cameras[c][1].copy()

            def get_pose(self,c):
                a.access('pose',c)
                return a.cameras[c][0].copy()

            def get_depth(self,c):
                a.access('depth',c)
                return np.zeros(SIZE,np.float32),np.zeros(SIZE,bool)

        def parse(name,dataset_dir):
            require(name==NAME and Path(dataset_dir)==a.root,'Unexpected real acquisition address')
            return RealViews(name)

        def split(db,split_type='validation'):
            require(isinstance(db,RealViews) and split_type=='validation','Foreign Bear split request')
            database.random.seed(6033)
            a.split_calls+=1
            return [[n for n,_ in a.split[role]] for role in TRAIN_ROLES]

        build=renderer.build_imgs_info

        def build_scoped(db,ids,is_nerf=False):
            roles=[role for role in TRAIN_ROLES if list(ids)==[n for n,_ in a.split[role]]]
            require(isinstance(db,RealViews) and len(roles)==1 and not is_nerf,'Detached Bear RGB dispatch')
            with a.visiting(roles[0]):
                return build(db,ids,is_nerf)

        with ExitStack() as stack:
            for module in (renderer,train_dataset):
                stack.enter_context(patch.object(module,'parse_database_name',parse))
                stack.enter_context(patch.object(module,'get_database_split',split))
            stack.enter_context(patch.object(renderer,'build_imgs_info',build_scoped))
            yield


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('calibration',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    spec=data()
    files=stage(args.output,args.calibration,spec,('train',))
    write(args.output.with_suffix('.manifest.json'),dict(roles=['train'],mask_policy=MASK_POLICY,files=files))
    print(args.output.with_suffix('.manifest.json'))


if __name__=='__main__':
    main()
