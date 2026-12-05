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


def prepare(filename, im, annotations, orientation='exif'):
    from PIL import Image, ImageDraw, ImageOps

    # 11664 x 8750 is 102,060,000 pixels. Keep a bounded safety limit.
    Image.MAX_IMAGE_PIXELS = 120_000_000
    expected = im['width'], im['height']
    with Image.open(filename) as src:
        raw = src.size
        exif = src.getexif().get(274, 1)
        if raw[0] * raw[1] > Image.MAX_IMAGE_PIXELS:
            raise ValueError(f'Plik przekracza limit 120 MP: {filename}')
        turned = raw[::-1] if exif in (5, 6, 7, 8) and orientation == 'exif' else raw
        if turned != expected:
            raise ValueError(f'Size mismatch: {filename}; COCO={expected}, JPG={raw}, EXIF={exif}, tryb={orientation}')
        if src.format == 'JPEG':
            src.draft('RGB', (640, 640))
        image = (ImageOps.exif_transpose(src) if orientation == 'exif' else src).convert('RGB')
    image.thumbnail((640, 640), Image.Resampling.BILINEAR)
    nw, nh = image.size
    w, h = expected
    masks, boxes = [], []
    for ann in annotations:
        mask = Image.new('L', image.size)
        draw = ImageDraw.Draw(mask)
        for poly in ann['segmentation']:
            draw.polygon([(x * nw / w, y * nh / h)
                          for x, y in zip(poly[::2], poly[1::2])], fill=1)
        box = mask.getbbox()
        if box is None:
            raise ValueError(f"Empty mask: image_id={im['id']}, annotation_id={ann['id']}")
        masks.append(mask)
        boxes.append(box)
    return image, masks, boxes



def publish(src, dst):
    with src.open('rb') as inp, dst.open('wb') as out:
        shutil.copyfileobj(inp, out, length=4 * 1024 * 1024)


def main():
    p = argparse.ArgumentParser(description='Mask R-CNN CPU pilot on polygon COCO')
    p.add_argument('--coco', required=True)
    p.add_argument('--images')
    p.add_argument('--out')
    p.add_argument('--limit', type=int, default=20)
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--orientation', choices=('exif', 'raw'), default='exif')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--coco-only', action='store_true')
    mode.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    if not (1 <= a.limit <= 1000 and 1 <= a.epochs <= 10 and 1 <= a.threads <= 16):
        p.error('Allowed: limit 1..1000, epochs 1..10, threads 1..16')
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
    image_counts = Counter(cats[cid][1] for i in ids for cid in {ann['category_id'] for ann in anns[i]})
    print(f'COCO_OK images={len(images)} eligible={len(anns)} selected={len(ids)} classes={dict(image_counts)}', flush=True)
    if a.coco_only:
        return
    root = path(a.images)
    samples = {}
    missing_images = []
    for i in ids:
        filename = root.joinpath(*rels[i].parts)
        print(f'LOAD_IMAGE image_id={i} file={rels[i]}', flush=True)
        try:
            samples[i] = prepare(filename, images[i], anns[i], a.orientation)
        except FileNotFoundError:
            missing_images.append(i)
            print(f'SKIP_MISSING_IMAGE image_id={i} file={rels[i]}', flush=True)
    ids = [i for i in ids if i in samples]
    if not ids:
        raise ValueError('No readable annotated images remain after skipping missing image files')
    image_counts = Counter(cats[cid][1] for i in ids for cid in {ann['category_id'] for ann in anns[i]})
    print(
        f'INPUT_OK images={len(samples)} skipped_missing={len(missing_images)} classes={dict(image_counts)}',
        flush=True,
    )
    if a.check_only:
        return

    out = path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    result_names = ['model.pt', 'training_metrics.json', 'selected_images.json']
    for name in result_names:
        if (out / name).exists():
            raise FileExistsError(f'Use a fresh --out prefix: {out / name}')
    manifest = [{'image_id': i, 'file_name': rels[i].as_posix(),
                 'classes': sorted({cats[ann['category_id']][1] for ann in anns[i]})} for i in ids]

    import torch
    import torchvision
    from torchvision.models.detection import (
        MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn,
    )
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
    from torchvision.transforms.functional import pil_to_tensor
    torch.manual_seed(42)
    torch.set_num_threads(a.threads)
    cfg = {'num_classes': len(cats)+1, 'min_size': 384, 'max_size': 640}
    # Keep COCO-pretrained backbone and proposal features, and replace the
    # class-specific heads for this dataset's categories.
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
    total = a.epochs * len(ids)
    print(f'TRAINING_STARTED architecture=maskrcnn_resnet50_fpn device=cpu steps={total}', flush=True)
    for epoch in range(1, a.epochs + 1):
        for i in ids:
            img, masks, boxes = samples[i]
            x = pil_to_tensor(img).float() / 255.0
            target = {'boxes': torch.tensor(boxes, dtype=torch.float32),
                      'labels': torch.tensor([cats[ann['category_id']][0] for ann in anns[i]], dtype=torch.int64),
                      'masks': torch.stack([pil_to_tensor(m)[0] for m in masks])}
            opt.zero_grad(set_to_none=True)
            losses = model([x], [target])
            loss = sum(losses.values())
            if not torch.isfinite(loss).item():
                raise RuntimeError(f'Non-finite training loss at image_id={i}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
            opt.step()
            row = {'step': len(history)+1, 'epoch': epoch, 'image_id': i, 'loss': loss.item(),
                   **{k: v.item() for k,v in losses.items()}}
            history.append(row)
            print(f"TRAIN_STEP_OK step={row['step']}/{total} image_id={i} loss={row['loss']:.5f} mask_loss={row['loss_mask']:.5f}", flush=True)
    summary = {'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__),
               'epochs': a.epochs, 'image_count': len(ids), 'class_image_counts': dict(image_counts),
               'architecture': 'maskrcnn_resnet50_fpn',
               'initial_weights': 'COCO pretrained; dataset-specific prediction heads initialized randomly',
               'seed': 42,
               'orientation': a.orientation, 'steps': history}
    with TemporaryDirectory() as work:
        local = Path(work)
        torch.save({'model_state_dict': model.state_dict(), 'architecture': summary['architecture'],
                    'model_config': cfg, 'label_to_name': names, 'orientation': a.orientation,
                    'torch': summary['torch'], 'torchvision': summary['torchvision']}, local / 'model.pt')
        (local / 'selected_images.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        (local / 'training_metrics.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
        for name in result_names:
            print(f'UPLOAD {name}', flush=True)
            publish(local / name, out / name)
    print(f'OUTPUT_SAVED {a.out}', flush=True)


if __name__ == '__main__':
    main()
