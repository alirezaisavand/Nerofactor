import numpy as np
from PIL import Image
import pytest

from tools.gate31_segmentation_batch import track_agreement
from tools.multiview_segmentation import Budget, colmap_centers, combine, groups, prompt_pixels, read_mask, run_case, score


def test_camera_gap_reset_and_order(tmp_path):
    p=tmp_path/'images.txt'
    p.write_text('# paired pose and track lines\n1 1 0 0 0 1 0 0 1 one.jpg\n\n'
                 '2 1 0 0 0 0 0 1 1 two.jpg\n12 10 -1\n')
    assert colmap_centers(p)=={'one.jpg':[-1.,0.,0.],'two.jpg':[0.,0.,-1.]}
    fs=[dict(view=x) for x in ([1,0,0],[.99,.1,0],[-1,0,0],[0,1,0])]
    assert groups(fs,'capture',35)==[[0,1],[2],[3]]
    assert groups(fs,'camera',35)==[[0,1],[2],[3]]
    assert groups([{}, {}, {}],'capture',35,2)==[[0,1],[2]]
    with pytest.raises(ValueError):
        groups([{},{}],'camera')


def test_prompt_pixels_and_scopes():
    x=prompt_pixels(dict(provenance='image-only',points=[[.5,.5]],labels=[1]),(9,11))
    np.testing.assert_array_equal(x['points'],[[5.,4.]])
    assert x['box'] is None
    with pytest.raises(ValueError):
        prompt_pixels(dict(provenance='truth',box=[0.,0.,1.,1.]),(32,32))


def test_alignment_metrics_are_not_votes():
    m=np.zeros((21,21),bool);m[4:16,4:16]=True
    n=np.zeros_like(m);n[4:16,6:18]=True
    still,fused,d,trimap=combine(m*2-1,m*2-1,n*2-1,True)
    np.testing.assert_array_equal(fused,m)
    assert iou_value(d['forward_reverse_IoU'])==.714
    assert 'directional_drift' in d['reasons']
    assert trimap[10,10]==255 and trimap[2,2]==0 and trimap[8,5]==128
    s=score(m,m);assert s['IoU']==s['boundary_F']==1.
    assert score(n,m)['IoU']<1.
    assert track_agreement({'a':m,'b':n},[['a','b']],[{'a':[5,8],'b':[5,8]}])['agreement']==0


def iou_value(x):
    return round(x,3)


def test_case_exports_preserve_rgb_and_bidirectional_routes(tmp_path):
    rgb=tmp_path/'rgb'
    rgb.mkdir()
    for i in range(3):
        Image.fromarray(np.full((16,16,3),20+i,np.uint8)).save(rgb/f'{i}.jpg')
    counts=Budget(dict(image_predictions=3,video_frame_returns=6,video_states=2))
    calls=[]
    class FakeSAM:
        def image(self,image,prompt,b):
            b.add('image_predictions')
            calls.append(prompt)
            x=-np.ones(image.shape[:2],np.float32);x[4:12,4:12]=1
            return x
        def video(self,p,keys,shape,count,reverse,b):
            b.add('video_states');b.add('video_frame_returns',count)
            calls.append((set(keys),reverse))
            assert (p/'00000.jpg').read_bytes()==(rgb/'0.jpg').read_bytes()
            return {i:np.ones(shape,np.float32) for i in range(count)}
    case=dict(frames=[dict(id=str(i),file=f'{i}.jpg') for i in range(3)],groups=[[0,1,2]])
    prompts={i:dict(box=[.1,.1,.9,.9],points=[[.5,.5]],labels=[1],provenance='image-only') for i in ('0','2')}
    report=run_case(case,rgb,prompts,tmp_path/'output',FakeSAM(),counts)
    assert calls[:2]==[({0,2},False),({0,2},True)]
    assert 'points' not in calls[3]
    assert not report['1']['prompted'] and report['1']['box_source']=='0'
    assert read_mask(tmp_path/'output/1/independent.png').sum()==64
    assert read_mask(tmp_path/'output/1/propagated.png').sum()==256
