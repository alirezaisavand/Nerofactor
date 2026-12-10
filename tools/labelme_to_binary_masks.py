"""Rasterize independently drawn Labelme polygons on a hash-bound image panel."""
import argparse
import base64
import io
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.gate31_segmentation_batch import checked, record
from tools.multiview_segmentation import boundary, dump, load, require

FOREGROUND = 'foreground'
BACKGROUND = ('background', 'hole')
BOX = getattr(Image, 'Resampling', Image).BOX


def rgb(path, size):
    with Image.open(path) as image:
        require(image.size == size and image.mode == 'RGB' and image.getexif().get(274, 1) in (0, 1),
                f'Unexpected image dimensions, RGB mode or orientation: {path}')
        return np.array(image)


def verify_embedded(data, path, pixels):
    if data is None:
        return 'absent'
    require(isinstance(data, str) and bool(data), 'Invalid embedded imageData')
    encoded = base64.b64decode(data, validate=True)
    if encoded == path.read_bytes():
        return 'identical file bytes'
    embedded = rgb(io.BytesIO(encoded), pixels.shape[1::-1])
    require(np.array_equal(embedded, pixels), f'Embedded RGB differs from {path}')
    return 'identical decoded RGB'


def polygons(annotation, size):
    by_label = {key: [] for key in (FOREGROUND, *BACKGROUND)}
    require(not annotation.get('flags'), 'Unsupported nonempty Labelme file flags')
    require(isinstance(annotation.get('shapes'), list), 'Missing Labelme shape list')
    for shape in annotation['shapes']:
        kind, label = shape.get('shape_type'), shape.get('label')
        require(kind == 'polygon' and label in by_label, f'Unsupported Labelme shape: {(kind, label)!r}')
        require(shape.get('mask') is None and not shape.get('flags'), 'Unsupported mask data or shape flags')
        points = np.asarray(shape['points'], dtype=np.float64)
        require(points.ndim == 2 and points.shape[1] == 2 and len(np.unique(points, axis=0)) >= 3
                and np.isfinite(points).all() and (points >= 0).all() and (points <= size).all(),
                'Invalid polygon coordinates')
        by_label[label].append(points)
    require(bool(by_label[FOREGROUND]), 'No foreground polygons')
    return by_label


def rasterize(by_label, size, scale=1.):
    """Test destination pixel centers in source coordinates with even–odd fill."""
    width, height = size
    xs = (np.arange(width) + .5) / scale
    ys = (np.arange(height) + .5) / scale

    def union(polys):
        mask = np.zeros((height, width), dtype=bool)
        for points in polys:
            x, y = points.T
            next_x, next_y = np.roll(x, -1), np.roll(y, -1)
            for row in np.flatnonzero((ys >= y.min()) & (ys < y.max())):
                center = ys[row]
                edges = (y > center) != (next_y > center)
                intersections = np.sort(x[edges] + (center-y[edges]) *
                                        (next_x[edges]-x[edges]) / (next_y[edges]-y[edges]))
                require(len(intersections) % 2 == 0, 'Unpaired polygon intersections')
                columns = np.searchsorted(xs, intersections)
                for left, right in columns.reshape(-1, 2):
                    mask[row, left:right] = True
        return mask

    mask = union(by_label[FOREGROUND])
    mask &= ~union([polygon for label in BACKGROUND for polygon in by_label[label]])
    require(mask.any() and not mask.all(), 'Expected a nonempty silhouette with background')
    return mask


def contact_sheet(prepared, path):
    tile_width, tile_height = 174, 228
    panel = Image.new('RGB', (6*tile_width, ((len(prepared)+1)//2)*tile_height), '#ffffff')
    draw = ImageDraw.Draw(panel)
    for index, item in enumerate(prepared):
        photo, mask = item['photo'], item['mask']
        marked = photo.copy()
        marked[boundary(mask)] = (0, 255, 235)
        margin_x = (index % 2) * 3 * tile_width
        margin_y = (index // 2) * tile_height
        draw.text((margin_x+6, margin_y+3),
                  f"{item['filename']}  |  camera {item['id']}", fill='#111111')
        for column, (title, image) in enumerate([
                ('Photo', Image.fromarray(photo)),
                ('Manual mask', Image.fromarray(mask.astype(np.uint8) * 255)),
                ('Manual boundary', Image.fromarray(marked))]):
            x = margin_x + column*tile_width + 6
            draw.text((x, margin_y+18), title, fill='#333333')
            panel.paste(ImageOps.contain(image, (tile_width-12, tile_height-37)),
                        (x, margin_y+33))
    with path.open('xb') as stream:
        panel.save(stream, format='JPEG', quality=90)


def convert(panel, labelme, output, manifest, sheet, source_rgb=None, registration=None):
    rows = load(panel)['rows']
    ids = [str(row['id']) for row in rows]
    photos = [Path(row['file']) for row in rows]
    require(ids and len(set(ids)) == len(set(path.stem for path in photos)) == len(rows)
            and all(Path(i).name == i and i not in ('', '.', '..') for i in ids),
            'Invalid or repeated panel identities')
    require({p.name for p in labelme.glob('*.json')} == {p.stem+'.json' for p in photos},
            'Labelme directory does not contain exactly the panel JSONs')
    require(all(not p.exists() for p in (output, manifest, sheet)), 'Use fresh output and evidence paths')
    require((source_rgb is None) == (registration is None),
            'Cross-grid annotations require both source RGB and a registration record')
    audit = load(registration) if registration else None
    prepared = []
    proxies = []
    for camera, row, photo_path in zip(ids, rows, photos):
        filename = photo_path.name
        path = labelme/(photo_path.stem+'.json')
        annotation = load(path)
        require(Path(annotation['imagePath']).name == filename, f'Labelme filename differs: {path}')
        size = (row['width'], row['height'])
        authored_size = (annotation['imageWidth'], annotation['imageHeight'])
        require(all(type(n) is int and n > 0 for n in authored_size), f'Invalid Labelme dimensions: {path}')
        checked(photo_path, row['image'])
        photo = rgb(photo_path, size)

        source = photo_path
        authored_rgb = photo
        scale = 1.
        if authored_size != size:
            require(audit is not None and list(authored_size) == audit['original_wh']
                    and list(size) == audit['processed_wh'], f'Unregistered image dimensions: {path}')
            scale = size[0]/authored_size[0]
            require(scale == size[1]/authored_size[1] == audit['scale_both_axes'],
                    f'Expected the fixed full-frame isotropic registration: {path}')
            source = source_rgb/filename
            authored_rgb = rgb(source, authored_size)
            # Only an in-memory photo correspondence check. Mask pixels are
            # always sampled from continuous polygons, never from this image.
            proxies.append(np.asarray(Image.fromarray(authored_rgb).resize(size, BOX)))
        else:
            proxies.append(photo)

        embedded = verify_embedded(annotation.get('imageData'), source, authored_rgb)
        classified = polygons(annotation, authored_size)
        authored_mask = rasterize(classified, authored_size)
        mask = rasterize(classified, size, scale) if scale != 1 else authored_mask
        prepared.append(dict(id=camera, filename=filename, photo=photo, mask=mask, metadata=dict(
            cohort=row.get('cohort'), labelme_file=str(path), labelme=record(path),
            labelme_version=annotation.get('version'), embedded_image=embedded,
            photo=str(photo_path), photo_identity=row['image'], authored_image=str(source),
            authored_image_identity=record(source), authored_wh=list(authored_size), scorer_wh=list(size),
            scorer_from_authored_scale=scale, polygon_count=Counter(s['label'] for s in annotation['shapes']),
            vertex_count=sum(len(s['points']) for s in annotation['shapes']),
            foreground_pixels=int(mask.sum()), foreground_fraction=float(mask.mean()),
            authored_foreground_pixels=int(authored_mask.sum()), authored_foreground_fraction=float(authored_mask.mean()),
            border_foreground_pixels=int(mask[0].sum()+mask[-1].sum()+mask[1:-1, 0].sum()+mask[1:-1, -1].sum()))))

    for index, item in enumerate(prepared):
        meta = item['metadata']
        if meta['scorer_from_authored_scale'] == 1:
            continue
        target = item['photo'].astype(np.int16)
        distances = [(float(np.abs(target-proxy).mean()), i) for i, proxy in enumerate(proxies)
                     if proxy.shape == target.shape]
        first, best_index = min(distances)
        require(best_index == index and all(v > first for v, i in distances if i != index),
                f'Authored photo correspondence is ambiguous: {item["filename"]}')
        other = min((v for v, i in distances if i != index), default=None)
        error = np.abs(target-proxies[index])
        meta['rgb_correspondence'] = dict(comparison='in-memory area-reduced RGB vs frozen JPEG',
            tested_panel_photos=len(distances), matched_mae_8bit=first, matched_p95_8bit=float(np.quantile(error, .95)),
            nearest_other_mae_8bit=other)

    output.mkdir()
    for item in prepared:
        mask_path = output/(item['id']+'.png')
        expected = item['mask'].astype(np.uint8) * 255
        Image.fromarray(expected).save(mask_path)
        with Image.open(mask_path) as image:
            actual = np.asarray(image)
            require(image.format == 'PNG' and image.mode == 'L' and actual.dtype == np.uint8
                    and np.array_equal(actual, expected), f'PNG export roundtrip differs: {mask_path}')
        item['metadata'].update(mask_file=mask_path.name, mask=record(mask_path), png_mode='L', bit_depth=8,
                                values=np.unique(actual).tolist())
    contact_sheet(prepared, sheet)
    dump(manifest, dict(panel=str(panel), panel_identity=record(panel),
        registration=dict(path=str(registration), identity=record(registration)) if registration else None,
        rasterization='Even–odd per polygon at pixel centers, half-open scanlines and spans. '
                      'Union foreground, then subtract union of background and hole. Direct continuous-coordinate '
                      'sampling on both grids. No morphology, mask resizing or boundary refinement.',
        purpose='Independent manual evaluation references. No model prompts or fitting masks.',
        masks_directory=str(output), contact_sheet=record(sheet),
        rows={item['id']: item['metadata'] for item in prepared}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('panel', 'labelme', 'output', 'manifest', 'contact_sheet'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--source-rgb', type=Path)
    parser.add_argument('--registration', type=Path)
    args = parser.parse_args()
    convert(args.panel, args.labelme, args.output, args.manifest, args.contact_sheet,
            args.source_rgb, args.registration)


if __name__ == '__main__':
    main()
