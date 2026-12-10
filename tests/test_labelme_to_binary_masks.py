import base64

import numpy as np
from PIL import Image
import pytest

from tools.labelme_to_binary_masks import polygons, rasterize, verify_embedded


def shape(label, x0, y0, x1, y1):
    return dict(label=label, shape_type='polygon', points=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def test_unions_and_subtracts_before_direct_sampling():
    annotated = dict(shapes=[
        shape('foreground', 0, 0, 6, 6),
        shape('foreground', 4, 4, 8, 8),
        shape('hole', 2, 2, 4, 4),
        shape('background', 6, 6, 8, 8),
    ])
    p = polygons(annotated, (10, 10))
    expected = np.zeros((5, 5), dtype=bool)
    expected[:3, :3] = True
    expected[1, 1] = False
    expected[3, 2] = expected[2, 3] = True
    np.testing.assert_array_equal(rasterize(p, (5, 5), scale=.5), expected)


def test_rejects_unknown_labels_unhandled_shapes_and_embedded_rgb_mismatch(tmp_path):
    p = shape('tray', 0, 0, 4, 4)
    with pytest.raises(ValueError, match='tray'):
        polygons(dict(shapes=[p]), (6, 6))
    p.update(label='foreground', shape_type='rectangle')
    with pytest.raises(ValueError, match='rectangle'):
        polygons(dict(shapes=[p]), (6, 6))
    image = tmp_path/'image.png'
    pixels = np.zeros((6, 6, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(image)
    embedded = base64.b64encode(image.read_bytes()).decode()
    assert verify_embedded(embedded, image, pixels) == 'identical file bytes'
    other = tmp_path/'other.png'
    Image.fromarray(pixels+1).save(other)
    embedded = base64.b64encode(other.read_bytes()).decode()
    with pytest.raises(ValueError, match='Embedded RGB differs'):
        verify_embedded(embedded, image, pixels)
