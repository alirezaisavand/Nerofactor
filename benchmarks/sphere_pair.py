"""Camera contract shared by the new acquisition and the full-frame Stage I adapter."""
import hashlib
import json
from pathlib import Path

import numpy as np

SOURCE = Path('/home/isavand/paper/data/nerf_synthetic/sphere/transforms_train.json')
POSE_HASH = 'c39d4423b0a0ae7da607c822e2b6d22fb20a0582cd85d4ddb93ceaf9fca46630'
SIZE = 1080
ALL = tuple(range(1,101))
HELD = ALL[9::10]
VAL = (5,)
FIT = tuple(i for i in ALL if i not in HELD + VAL)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def calibration():
    check(digest(SOURCE) == POSE_HASH, 'Unrecognized camera input')
    d = json.loads(SOURCE.read_bytes())
    f = SIZE * 50 / 36
    check(abs(f-SIZE/(2*np.tan(.5*d['camera_angle_x'])))<.001, 'Lens mismatch')
    K = np.array([[f,0,SIZE/2],[0,f,SIZE/2],[0,0,1.]])
    check(len(d['frames']) == len(ALL), 'Camera inventory changed')
    for i, item in enumerate(d['frames'],1):
        check(Path(item['file_path'].replace(chr(92), '/')).stem == f'{i:04}', 'Unexpected camera id')
        m = np.asarray(item['transform_matrix'])
        # Preserve the exact archived c2w entries. Only switch axes and world units.
        r = np.diag([1.,-1.,-1.]) @ m[:3,:3].T
        check(np.linalg.det(r) > .999998 and np.max(abs(r@r.T-np.eye(3))) < 2e-6, 'Invalid pose')
        yield i, np.column_stack((r, -r @ m[:3,3]/2)), K


def primary(pose, K, index):
    y,x = np.divmod(index, SIZE)
    d = np.stack(((x+.5-K[0,2])/K[0,0], (y+.5-K[1,2])/K[1,1], np.ones_like(x)), -1) @ pose[:,:3]
    return -pose[:,:3].T @ pose[:,3], d/np.linalg.norm(d,axis=-1,keepdims=True)


def camera_bytes():
    view = {str(i):[p.tolist(),k.tolist()] for i,p,k in calibration() if i in FIT+VAL}
    return json.dumps(view, sort_keys=True, separators=(',',':')).encode()
