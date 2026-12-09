"""CPU smoke test for polygon instance segmentation. No data bundled."""
import argparse
import json
import math
import shutil
from collections import Counter, defaultdict, deque
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory


def path(value):
    if value.startswith('gs://'):
        rel = PurePosixPath(value[5:])
        if not rel.parts or rel.is_absolute() or '..' in rel.parts:
            raise ValueError(f'Niepoprawne URI: {value}')
        return Path('/gcs').joinpath(*rel.parts)
    return Path(value)


def indexed(rows, name):
    out = {row['id']: row for row in rows}
    if len(out) != len(rows):
        raise ValueError(f'Powtorzone ID: {name}')
    return out


def read_coco(coco_path):
    data = json.loads(coco_path.read_text(encoding='utf-8-sig'))
    images = indexed(data['images'], 'images')
    rels = {}
    for i, im in images.items():
        rel = PurePosixPath(im['file_name'].replace('\\', '/'))
        if not rel.parts or rel.is_absolute() or '..' in rel.parts or ':' in str(rel):
            raise ValueError(f'file_name musi byc sciezka wzgledna: {rel}')
        if any(type(im[k]) is not int or im[k] < 1 for k in ('width', 'height')):
            raise ValueError(f'Niepoprawne wymiary w images: ID {i}')
        rels[i] = rel
    if len(set(rels.values())) != len(rels):
        raise ValueError('Powtorzone file_name w COCO')
    rows = indexed(data['categories'], 'categories')
    cats = {cid: (label, rows[cid]['name']) for label, cid in enumerate(
        (cid for cid in sorted(rows) if rows[cid]['name'].strip().lower() != '_background_'), 1)}
    anns = defaultdict(list)
    counts = Counter()
    for aid, ann in indexed(data['annotations'], 'annotations').items():
        i, cid = ann['image_id'], ann['category_id']
        if i not in images or cid not in cats:
            raise ValueError(f'Adnotacja {aid}: brak zdjecia lub klasy, albo etykieta tla')
        poly = ann.get('segmentation')
        if ann.get('iscrowd') or ann.get('ignore') or not isinstance(poly, list) or not poly:
            raise ValueError(f'Adnotacja {aid}: oczekiwano poligonow, bez crowd/ignore/RLE')
        for ring in poly:
            if (not isinstance(ring, list) or len(ring) < 6 or len(ring) % 2
                    or not all(type(v) in (float, int) and math.isfinite(v) for v in ring)):
                raise ValueError(f'Adnotacja {aid}: niepoprawny poligon')
        anns[i].append(ann)
        counts[cid] += 1
    if not anns:
        raise ValueError('Brak zdjec z adnotacjami')
    return images, rels, cats, anns, counts


def order_samples(anns, active_categories):
    queues = {cid: deque() for cid in sorted(active_categories)}
    for i in sorted(anns):
        for cid in sorted({a['category_id'] for a in anns[i]}):
            queues[cid].append(i)
    ids, seen = [], set()
    while any(queues.values()):
        for queue in queues.values():
            while queue and queue[0] in seen:
                queue.popleft()
            if queue:
                i = queue.popleft()
                ids.append(i)
                seen.add(i)
    return ids


def tile_starts(length, tile_size, overlap):
    if length <= tile_size:
        return [0]
    stride = tile_size - overlap
    starts = list(range(0, length - tile_size + 1, stride))
    if starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


def annotation_bounds(ann):
    xs = [x for ring in ann['segmentation'] for x in ring[::2]]
    ys = [y for ring in ann['segmentation'] for y in ring[1::2]]
    return min(xs), min(ys), max(xs), max(ys)


def spread_windows(windows, limit):
    if not limit or len(windows) <= limit:
        return windows
    if limit == 1:
        return [windows[len(windows) // 2]]
    indexes = [round(i * (len(windows) - 1) / (limit - 1)) for i in range(limit)]
    return [windows[i] for i in indexes]


def prepare_tiled_samples(filename, im, annotations, category_labels, category_names, output_dir,
                          tile_size=640, overlap=128, max_tiles=0,
                          background_tiles=0, min_mask_area=1, orientation='exif'):
    """Make one crop per annotated instance, retaining all labeled objects inside it."""
    from PIL import Image, ImageDraw, ImageOps

    Image.MAX_IMAGE_PIXELS = 120_000_000
    expected = (im['width'], im['height'])
    with Image.open(filename) as src:
        raw = src.size
        exif = src.getexif().get(274, 1)
        oriented_size = raw[::-1] if exif in (5, 6, 7, 8) and orientation == 'exif' else raw
        if oriented_size != expected:
            raise ValueError(f'Size mismatch: {filename}; COCO={expected}, JPG={raw}, EXIF={exif}, orientation={orientation}')
        image = (ImageOps.exif_transpose(src) if orientation == 'exif' else src).convert('RGB')

    width, height = image.size
    samples=[]
    for number, ann in enumerate(annotations, 1):
        xs=[x for ring in ann['segmentation'] for x in ring[::2]]
        ys=[y for ring in ann['segmentation'] for y in ring[1::2]]
        cx,cy=(min(xs)+max(xs))/2,(min(ys)+max(ys))/2
        x0=max(0,min(round(cx-tile_size/2),max(0,width-tile_size)))
        y0=max(0,min(round(cy-tile_size/2),max(0,height-tile_size)))
        x1,y1=min(width,x0+tile_size),min(height,y0+tile_size)
        tile=Image.new('RGB',(tile_size,tile_size),(0,0,0))
        tile.paste(image.crop((x0,y0,x1,y1)),(0,0))
        masks, boxes, labels, class_names = [], [], [], []
        # Center each crop on its own instance, and retain every labeled object
        # visible in that crop so nearby insulators are not treated as background.
        for visible in annotations:
            vxs=[x for ring in visible['segmentation'] for x in ring[::2]]
            vys=[y for ring in visible['segmentation'] for y in ring[1::2]]
            if max(vxs) < x0 or min(vxs) >= x0+tile_size or max(vys) < y0 or min(vys) >= y0+tile_size:
                continue
            mask=Image.new('L',(tile_size,tile_size),0)
            draw=ImageDraw.Draw(mask)
            for ring in visible['segmentation']:
                draw.polygon([(round(x-x0),round(y-y0)) for x,y in zip(ring[::2],ring[1::2])],fill=1)
            if mask.histogram()[1] < min_mask_area:
                continue
            bbox=mask.getbbox()
            if bbox is None:
                continue
            masks.append(mask)
            boxes.append([float(v) for v in bbox])
            labels.append(category_labels[visible['category_id']])
            class_names.append(category_names[visible['category_id']])
        if not masks:
            continue
        tile_name=f'image{im["id"]}_instance{number:05d}.jpg'
        tile_path=output_dir/tile_name
        tile.save(tile_path,format='JPEG',quality=95)
        mask_paths=[]
        for index, mask in enumerate(masks):
            mask_path=output_dir/f'image{im["id"]}_instance{number:05d}_mask{index:02d}.png'
            mask.point(lambda v:255 if v else 0).save(mask_path)
            mask_paths.append(str(mask_path))
        samples.append({'tile_id':len(samples)+1,'source_id':im['id'],'file_name':im['file_name'],
            'x':x0,'y':y0,'image_path':str(tile_path),'width':tile_size,'height':tile_size,
            'mask_paths':mask_paths,'boxes':boxes,'labels':labels,'classes':sorted(set(class_names))})
    image.close()
    return samples


def publish(src, dst):
    with src.open('rb') as inp, dst.open('wb') as out:
        shutil.copyfileobj(inp, out, length=4 * 1024 * 1024)


def main():
    p = argparse.ArgumentParser(description='Instance-centered crop Mask R-CNN training on polygon COCO')
    p.add_argument('--coco', required=True)
    p.add_argument('--images')
    p.add_argument('--out')
    p.add_argument('--limit', type=int, default=20)
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--orientation', choices=('exif', 'raw'), default='exif')
    p.add_argument('--tile-size', type=int, default=640)
    p.add_argument('--overlap', type=int, default=128)
    p.add_argument('--max-tiles-per-image', type=int, default=0, help='0 = keep one crop for every annotated instance')
    p.add_argument('--background-tiles-per-image', type=int, default=0)
    p.add_argument('--min-mask-area', type=int, default=32)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--coco-only', action='store_true')
    mode.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    if not (1 <= a.limit <= 1000 and 1 <= a.epochs <= 10 and 1 <= a.threads <= 16):
        p.error('Allowed: limit 1..1000, epochs 1..10, threads 1..16')
    if a.tile_size < 640 or not 0 <= a.overlap < a.tile_size:
        p.error('Require crop-size >= 640 and 0 <= overlap < crop-size')
    if a.max_tiles_per_image < 0 or a.background_tiles_per_image < 0 or a.min_mask_area < 1:
        p.error('Tile limits must be nonnegative and min-mask-area must be positive')
    if not a.coco_only and not a.images:
        p.error('--images is required')
    if not (a.coco_only or a.check_only) and not a.out:
        p.error('--out is required for training')
    print('APP_STARTED', flush=True)
    images, rels, cats, anns, counts = read_coco(path(a.coco))
    ids = order_samples(anns, counts)
    if a.limit > len(ids):
        p.error(f'--limit exceeds {len(ids)} annotated images')
    ids = ids[:a.limit]
    names = {label: name for label, name in cats.values()}
    category_labels = {cid: label for cid, (label, _) in cats.items()}
    category_names = {cid: name for cid, (_, name) in cats.items()}
    image_counts = Counter(category_names[cid] for i in ids for cid in {ann['category_id'] for ann in anns[i]})
    print(f'COCO_OK images={len(images)} eligible={len(anns)} selected={len(ids)} classes={dict(image_counts)}', flush=True)
    if a.coco_only:
        return
    root = path(a.images)
    out = path(a.out) if a.out else None
    result_names = ['model.pt', 'training_metrics.json', 'selected_images.json']
    if not a.check_only:
        out.mkdir(parents=True, exist_ok=True)
        for name in result_names:
            if (out / name).exists():
                raise FileExistsError(f'Use a fresh --out prefix: {out / name}')

    import torch
    import torchvision
    from PIL import Image
    from torchvision.models.detection import (
        MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn,
    )
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
    from torchvision.transforms.functional import pil_to_tensor
    torch.manual_seed(42)
    torch.set_num_threads(a.threads)

    with TemporaryDirectory(prefix='maskrcnn_tiles_') as work:
        tile_dir = Path(work) / 'tiles'
        tile_dir.mkdir()
        samples = []
        missing_images = []
        for i in ids:
            filename = root.joinpath(*rels[i].parts)
            print(f'PREPARE_IMAGE image_id={i} file={rels[i]}', flush=True)
            try:
                image_annotations = [dict(ann) for ann in anns[i]]
                for ann in image_annotations:
                    ann['_class_name'] = category_names[ann['category_id']]
                image_samples = prepare_tiled_samples(
                    filename, images[i], image_annotations, category_labels, category_names, tile_dir,
                    tile_size=a.tile_size, overlap=a.overlap,
                    max_tiles=a.max_tiles_per_image,
                    background_tiles=a.background_tiles_per_image,
                    min_mask_area=a.min_mask_area, orientation=a.orientation,
                )
                samples.extend(image_samples)
                positive_count = sum(bool(sample['boxes']) for sample in image_samples)
                print(
                    f'TILED image_id={i} tiles={len(image_samples)} positive={positive_count}',
                    flush=True,
                )
            except FileNotFoundError:
                missing_images.append(i)
                print(f'SKIP_MISSING_IMAGE image_id={i} file={rels[i]}', flush=True)

        positive_samples = [sample for sample in samples if sample['boxes']]
        if not positive_samples:
            raise ValueError('No positive tiles could be prepared from the available annotated images')
        used_source_ids = sorted({sample['source_id'] for sample in positive_samples})
        tile_class_counts = Counter(
            class_name for sample in positive_samples for class_name in sample['classes']
        )
        background_count = len(samples) - len(positive_samples)
        print(
            f'TILED_DATA_OK source_images={len(used_source_ids)} tiles={len(samples)} '
            f'positive_tiles={len(positive_samples)} background_tiles={background_count} '
            f'skipped_missing={len(missing_images)} classes={dict(tile_class_counts)}',
            flush=True,
        )
        if a.check_only:
            return

        cfg = {
            'num_classes': len(cats) + 1,
            'min_size': 384,
            'max_size': 640,
            'tile_size': a.tile_size,
            'overlap': a.overlap,
        }
        model = maskrcnn_resnet50_fpn(
            weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT,
            min_size=cfg['min_size'], max_size=cfg['max_size'],
        )
        box_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(box_features, cfg['num_classes'])
        mask_features = model.roi_heads.mask_predictor.conv5_mask.in_channels
        model.roi_heads.mask_predictor = MaskRCNNPredictor(mask_features, 256, cfg['num_classes'])
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
        history = []
        total = a.epochs * len(samples)
        print(
            f'TRAINING_STARTED architecture=maskrcnn_resnet50_fpn device=cpu '
            f'tile_size={a.tile_size} overlap={a.overlap} tiles={len(samples)} steps={total}',
            flush=True,
        )
        for epoch in range(1, a.epochs + 1):
            for sample in samples:
                with Image.open(sample['image_path']) as image_file:
                    img = image_file.convert('RGB')
                    x = pil_to_tensor(img).float() / 255.0
                if sample['mask_paths']:
                    mask_tensors = []
                    for mask_path in sample['mask_paths']:
                        with Image.open(mask_path) as mask_file:
                            mask_tensors.append(pil_to_tensor(mask_file.convert('L'))[0])
                    target_masks = torch.stack(mask_tensors).to(torch.uint8)
                else:
                    target_masks = torch.zeros(
                        (0, sample['height'], sample['width']), dtype=torch.uint8
                    )
                target = {
                    'boxes': torch.tensor(sample['boxes'], dtype=torch.float32).reshape(-1, 4),
                    'labels': torch.tensor(sample['labels'], dtype=torch.int64),
                    'masks': target_masks,
                }
                opt.zero_grad(set_to_none=True)
                losses = model([x], [target])
                loss = sum(losses.values())
                if not torch.isfinite(loss).item():
                    raise RuntimeError(f"Non-finite training loss at tile={sample['tile_id']}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
                opt.step()
                row = {
                    'step': len(history) + 1,
                    'epoch': epoch,
                    'source_image_id': sample['source_id'],
                    'tile_id': sample['tile_id'],
                    'loss': loss.item(),
                    **{key: value.item() for key, value in losses.items()},
                }
                history.append(row)
                print(
                    f"TRAIN_STEP_OK step={row['step']}/{total} epoch={epoch} "
                    f"image_id={sample['source_id']} tile_id={sample['tile_id']} "
                    f"loss={row['loss']:.5f} mask_loss={row['loss_mask']:.5f}",
                    flush=True,
                )

        summary = {
            'torch': str(torch.__version__),
            'torchvision': str(torchvision.__version__),
            'epochs': a.epochs,
            'source_image_count': len(used_source_ids),
            'tile_count': len(samples),
            'positive_tile_count': len(positive_samples),
            'background_tile_count': background_count,
            'skipped_missing_images': len(missing_images),
            'class_tile_counts': dict(tile_class_counts),
            'architecture': 'maskrcnn_resnet50_fpn',
            'initial_weights': 'COCO pretrained; dataset-specific prediction heads initialized randomly',
            'tile_size': a.tile_size,
            'overlap': a.overlap,
            'seed': 42,
            'orientation': a.orientation,
            'steps': history,
        }
        manifest = [
            {
                'tile_id': sample['tile_id'],
                'source_image_id': sample['source_id'],
                'file_name': sample['file_name'],
                'x': sample['x'],
                'y': sample['y'],
                'classes': sample['classes'],
            }
            for sample in samples
        ]
        local = Path(work) / 'artifacts'
        local.mkdir()
        torch.save(
            {
                'model_state_dict': model.state_dict(),
                'architecture': summary['architecture'],
                'model_config': cfg,
                'label_to_name': names,
                'orientation': a.orientation,
                'torch': summary['torch'],
                'torchvision': summary['torchvision'],
            },
            local / 'model.pt',
        )
        (local / 'selected_images.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        (local / 'training_metrics.json').write_text(
            json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8'
        )
        for name in result_names:
            print(f'UPLOAD {name}', flush=True)
            publish(local / name, out / name)
    print(f'OUTPUT_SAVED {a.out}', flush=True)


if __name__ == '__main__':
    main()
