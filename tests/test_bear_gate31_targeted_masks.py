
import numpy as np
from PIL import Image
import pytest

from tools import bear_gate31_targeted_masks as correction
from tools.gate31_segmentation_batch import record
from tools.multiview_segmentation import dump
from tools.stage_bear_gate31_targeted_masks import binary


def test_targeted_round_uses_one_optional_retry_and_keeps_both(tmp_path, monkeypatch):
    prompt=dict(provenance='image-only',box=[.1,.1,.9,.9],points=[[.4,.4]],labels=[1])
    revised=dict(prompt,provenance='targeted-image-correction',points=[[.4,.4],[.55,.64]],labels=[1,1])
    f=dict(frames={i:{'prompt':prompt} for i in correction.FRAMES},work={'max_image_predictions':4})
    calls=[]

    def candidate(model, counter, row, out, used_prompt):
        calls.append(out.relative_to(tmp_path).as_posix())
        counter.add('image_predictions')
        out.mkdir()
        dump(out/'prompt.json', used_prompt)
        Image.fromarray(np.array([[0,255]],dtype=np.uint8)).save(out/'mask.png')
        identity=record(out/'mask.png')
        dump(out/'candidate.json',dict(mask=identity,foreground_pixels=1))
        review=dict(action='accept',reason='RGB shows the full assembly and clean background.',
                    candidate_sha256=identity['sha256'])
        if out.parent.name=='36' and out.name=='attempt-1':
            review.update(action='retry',reason='Tray is absent in the RGB overlay.',defect='part-omission',prompt=revised)
        correction.atomic_dump(out/'review.json',review)

    monkeypatch.setattr(correction,'render_candidate',candidate)
    result=correction.coordinate_reviews(f,tmp_path,None,correction.Budget({'image_predictions':4}),float('inf'))
    assert calls==['36/attempt-1','49/attempt-1','36/attempt-2']
    assert [result[i]['attempt'] for i in correction.FRAMES]==[2,1]
    assert (tmp_path/'36/attempt-1/mask.png').is_file()


def test_prompt_and_mask_boundaries_are_strict(tmp_path):
    path=tmp_path/'bad.png'
    Image.fromarray(np.full((1024,768),128,np.uint8)).save(path)
    with pytest.raises(ValueError,match='binary'):
        binary(path)
    with pytest.raises(ValueError,match='point/box'):
        correction.validate_prompt(dict(provenance='image-only',box=[.1,.1,.9,.9],
            points=[[.4,.4]],labels=[1],mask='arbitrary.png'),'image-only')
    with pytest.raises(ValueError,match='positive'):
        correction.validate_prompt(dict(provenance='image-only',box=[.1,.1,.9,.9],
            points=[[.4,.4]],labels=[0]),'image-only')
