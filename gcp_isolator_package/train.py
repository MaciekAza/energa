"""Train Mask R-CNN on instance-centered crops from polygon COCO annotations."""
import argparse
import hashlib
import json
import math
import random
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


def split_images(ids, anns, validation_fraction=0.2, seed=42):
    """Deterministic multilabel-aware split at source-image granularity."""
    if len(ids) < 2:
        raise ValueError('Need at least two annotated source images for train/validation split')
    rng = random.Random(seed)
    shuffled = list(ids)
    rng.shuffle(shuffled)
    target = min(len(ids) - 1, max(1, round(len(ids) * validation_fraction)))
    labels = {i: {a['category_id'] for a in anns[i]} for i in ids}
    frequencies = Counter(cid for values in labels.values() for cid in values)
    desired = {cid: (min(n - 1, max(1, round(n * validation_fraction))) if n >= 2 else 0)
               for cid, n in frequencies.items()}
    rank = {i: index for index, i in enumerate(shuffled)}
    selected = set()
    covered = Counter()
    for cid in sorted(frequencies, key=lambda value: (frequencies[value], value)):
        candidates = sorted((i for i in ids if cid in labels[i]), key=lambda i: rank[i])
        for i in candidates:
            if covered[cid] >= desired[cid] or len(selected) >= target:
                break
            if i not in selected:
                selected.add(i)
                covered.update(labels[i])
    if len(selected) > target:
        selected = set(sorted(selected, key=lambda i: rank[i])[:target])
    if len(selected) < target:
        selected.update(i for i in shuffled if i not in selected and len(selected) < target)
    val = sorted(selected)
    train = sorted(set(ids) - selected)
    return train, val


def read_verified_negative_ids(value, images_root, images, rels, anns):
    """Resolve manually reviewed empty-image COCO IDs without editing the COCO file."""
    tokens = [token for token in value.replace(';', ',').replace('\n', ',').split(',') if token.strip()]
    if not tokens:
        raise ValueError('Provide at least two verified-negative image IDs')
    string_ids = {str(image_id): image_id for image_id in images}
    ids, seen = [], set()
    for token in tokens:
        key = token.strip()
        image_id = string_ids.get(key)
        if image_id is None:
            try:
                image_id = int(key)
            except ValueError:
                raise ValueError(f'Invalid COCO image ID: {key}') from None
            if image_id not in images:
                raise ValueError(f'COCO has no image with ID {key}')
        if image_id in seen:
            raise ValueError(f'Duplicate verified-negative image ID: {image_id}')
        if anns.get(image_id):
            raise ValueError(f'Image ID {image_id} has annotations and cannot be a verified negative')
        rel = rels[image_id]
        if not images_root.joinpath(*rel.parts).is_file():
            raise FileNotFoundError(f'Verified negative image is missing: ID {image_id}, {rel}')
        seen.add(image_id)
        ids.append(image_id)
    if len(ids) < 2:
        raise ValueError('At least two verified-negative image IDs are required for separate training and validation examples')
    return ids


def read_verified_negative_files(value, images_root):
    """Resolve manually reviewed image paths without requiring COCO image records."""
    tokens = [token.strip() for token in value.replace(';', ',').split(',') if token.strip()]
    if len(tokens) < 2:
        raise ValueError('Provide at least two verified-negative image file names')
    items, seen = [], set()
    for token in tokens:
        rel = PurePosixPath(token.replace('\\', '/'))
        if not rel.parts or rel.is_absolute() or '..' in rel.parts or ':' in str(rel):
            raise ValueError(f'Negative image path must be relative to --images: {token}')
        key = str(rel)
        if key in seen:
            raise ValueError(f'Duplicate verified-negative image path: {key}')
        if not images_root.joinpath(*rel.parts).is_file():
            raise FileNotFoundError(f'Verified negative image does not exist: {key}')
        items.append((key, rel))
        seen.add(key)
    return items


def tile_starts(length, size=640, overlap=128):
    if length <= size:
        return [0]
    stride = size - overlap
    starts = list(range(0, length - size + 1, stride))
    if starts[-1] != length - size:
        starts.append(length - size)
    return starts


def image_tile_coordinates(filename, tile_size=640, orientation='exif'):
    from PIL import Image, ImageOps
    Image.MAX_IMAGE_PIXELS = 120_000_000
    with Image.open(filename) as src:
        image = ImageOps.exif_transpose(src) if orientation == 'exif' else src
        width, height = image.size
    return [(x, y) for y in tile_starts(height, tile_size) for x in tile_starts(width, tile_size)]


def prepare_grid_tiles(filename, source_id, file_name, annotations, image_info,
                       category_labels, category_names, output_dir, tile_size=640,
                       orientation='exif'):
    """Create inference-grid tiles and clip all known instance polygons to each tile."""
    from PIL import Image, ImageDraw, ImageOps

    Image.MAX_IMAGE_PIXELS = 120_000_000
    with Image.open(filename) as src:
        raw = src.size
        exif = src.getexif().get(274, 1)
        oriented_size = raw[::-1] if exif in (5, 6, 7, 8) and orientation == 'exif' else raw
        expected = (image_info['width'], image_info['height'])
        if oriented_size != expected:
            raise ValueError(f'Size mismatch: {filename}; COCO={expected}, JPG={raw}, EXIF={exif}, orientation={orientation}')
        image = (ImageOps.exif_transpose(src) if orientation == 'exif' else src).convert('RGB')
    width, height = image.size
    samples = []
    for y0 in tile_starts(height, tile_size):
        for x0 in tile_starts(width, tile_size):
            tile = Image.new('RGB', (tile_size, tile_size), (0, 0, 0))
            tile.paste(image.crop((x0, y0, min(width, x0 + tile_size), min(height, y0 + tile_size))), (0, 0))
            masks, boxes, labels, classes = [], [], [], []
            for ann in annotations:
                xs = [x for ring in ann['segmentation'] for x in ring[::2]]
                ys = [y for ring in ann['segmentation'] for y in ring[1::2]]
                if max(xs) < x0 or min(xs) >= x0 + tile_size or max(ys) < y0 or min(ys) >= y0 + tile_size:
                    continue
                mask = Image.new('L', (tile_size, tile_size), 0)
                draw = ImageDraw.Draw(mask)
                for ring in ann['segmentation']:
                    draw.polygon([(round(x - x0), round(y - y0)) for x, y in zip(ring[::2], ring[1::2])], fill=1)
                if mask.histogram()[1] == 0:
                    continue
                bbox = mask.getbbox()
                if bbox is None:
                    continue
                masks.append(mask)
                boxes.append([float(v) for v in bbox])
                labels.append(category_labels[ann['category_id']])
                classes.append(category_names[ann['category_id']])
            # Unannotated regions on a positive image are unknown, not background.
            # Keep only tiles with at least one labeled instance for validation.
            if not boxes:
                continue
            name = f'val_{str(source_id).replace("/", "_")}_x{x0}_y{y0}.jpg'
            image_path = output_dir / name
            tile.save(image_path, format='JPEG', quality=95)
            mask_paths = []
            for index, mask in enumerate(masks):
                mask_path = output_dir / f'{Path(name).stem}_mask{index:03d}.png'
                mask.point(lambda value: 255 if value else 0).save(mask_path)
                mask_paths.append(str(mask_path))
            samples.append({'tile_id': len(samples) + 1, 'source_id': source_id,
                'file_name': str(file_name), 'x': x0, 'y': y0, 'image_path': str(image_path),
                'width': tile_size, 'height': tile_size, 'mask_paths': mask_paths,
                'boxes': boxes, 'labels': labels, 'classes': sorted(set(classes))})
    image.close()
    return samples


def prepare_negative_tiles(filename, image_id, rel_name, output_dir, tile_size=640,
                           orientation='exif', coordinates=None):
    from PIL import Image, ImageOps

    Image.MAX_IMAGE_PIXELS = 120_000_000
    with Image.open(filename) as src:
        image = (ImageOps.exif_transpose(src) if orientation == 'exif' else src).convert('RGB')
    width, height = image.size
    samples = []
    source_id = f'negative:{image_id}'
    prefix = hashlib.sha1(f'{image_id}:{rel_name}'.encode('utf-8')).hexdigest()[:10]
    if coordinates is None:
        coordinates = [(x, y) for y in tile_starts(height, tile_size) for x in tile_starts(width, tile_size)]
    for x0, y0 in coordinates:
            tile = Image.new('RGB', (tile_size, tile_size), (0, 0, 0))
            tile.paste(image.crop((x0, y0, min(width, x0 + tile_size), min(height, y0 + tile_size))), (0, 0))
            name = f'neg_{prefix}_{len(samples):06d}.jpg'
            image_path = output_dir / name
            tile.save(image_path, format='JPEG', quality=95)
            samples.append({'tile_id': len(samples) + 1, 'source_id': source_id,
                'file_name': str(rel_name), 'x': x0, 'y': y0, 'image_path': str(image_path),
                'width': tile_size, 'height': tile_size, 'mask_paths': [],
                'boxes': [], 'labels': [], 'classes': []})
    image.close()
    return samples


def target_for_sample(sample, torch, pil_to_tensor):
    from PIL import Image
    if sample['mask_paths']:
        mask_tensors = []
        for mask_path in sample['mask_paths']:
            with Image.open(mask_path) as mask_file:
                mask_tensors.append((pil_to_tensor(mask_file.convert('L'))[0] > 0).to(torch.uint8))
        target_masks = torch.stack(mask_tensors)
    else:
        target_masks = torch.zeros((0, sample['height'], sample['width']), dtype=torch.uint8)
    return {'boxes': torch.tensor(sample['boxes'], dtype=torch.float32).reshape(-1, 4),
            'labels': torch.tensor(sample['labels'], dtype=torch.int64), 'masks': target_masks}


def evaluate(model, samples, names, torch, pil_to_tensor, confidence=0.65, mask_iou=0.5):
    from PIL import Image
    totals = {label: Counter() for label in names}
    negative_fp_tiles = 0
    negative_tile_count = 0
    negative_sources = set()
    negative_sources_with_fp = set()
    positive_examples = []
    negative_examples = []
    matrix_labels = [0] + sorted(names)
    confusion = {str(row): {str(column): 0 for column in matrix_labels} for row in matrix_labels}
    model.eval()
    with torch.no_grad():
        for sample in samples:
            with Image.open(sample['image_path']) as image_file:
                image = pil_to_tensor(image_file.convert('RGB')).float() / 255.0
            target = target_for_sample(sample, torch, pil_to_tensor)
            output = model([image])[0]
            scores = output['scores'].detach().cpu()
            labels = output['labels'].detach().cpu()
            pred_masks = output['masks'].detach().cpu()[:, 0] >= 0.5
            keep = [i for i, score in enumerate(scores.tolist()) if score >= confidence]
            gt_masks = target['masks'].bool()
            gt_labels = target['labels']
            matched = set()
            ranked = sorted(keep, key=lambda i: float(scores[i]), reverse=True)
            for pred_index in ranked:
                label = int(labels[pred_index])
                candidates = [i for i in range(len(gt_labels)) if i not in matched]
                best_iou, best = 0.0, None
                for gt_index in candidates:
                    pred = pred_masks[pred_index]
                    gt = gt_masks[gt_index]
                    intersection = int((pred & gt).sum())
                    union = int((pred | gt).sum())
                    iou = intersection / union if union else 0.0
                    if iou > best_iou:
                        best_iou, best = iou, gt_index
                if best is not None and best_iou >= mask_iou:
                    matched.add(best)
                    true_label = int(gt_labels[best])
                    confusion[str(true_label)][str(label)] += 1
                    if true_label == label:
                        totals[label]['tp'] += 1
                    else:
                        if true_label in totals:
                            totals[true_label]['fn'] += 1
                        if label in totals:
                            totals[label]['fp'] += 1
                else:
                    confusion['0'][str(label)] += 1
                    if label in totals:
                        totals[label]['fp'] += 1
            for gt_index, label in enumerate(gt_labels.tolist()):
                if gt_index not in matched and label in totals:
                    confusion[str(label)]['0'] += 1
                    totals[label]['fn'] += 1
            if sample['source_id'].__class__ is str and str(sample['source_id']).startswith('negative:'):
                negative_tile_count += 1
                negative_sources.add(sample['source_id'])
                if keep:
                    negative_fp_tiles += 1
                    negative_sources_with_fp.add(sample['source_id'])
            example = (sample, image, target, output, keep)
            if str(sample['source_id']).startswith('negative:'):
                if len(negative_examples) < 12:
                    negative_examples.append(example)
                elif keep and not any(candidate[4] for candidate in negative_examples):
                    negative_examples[0] = example
            elif len(positive_examples) < 6:
                positive_examples.append(example)
    per_class = {}
    sums = Counter()
    for label, counts in totals.items():
        tp, fp, fn = counts['tp'], counts['fp'], counts['fn']
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[names[label]] = {'tp': tp, 'fp': fp, 'fn': fn, 'precision': precision,
                                   'recall': recall, 'f1': f1}
        sums.update(counts)
    tp, fp, fn = sums['tp'], sums['fp'], sums['fn']
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    examples = positive_examples[:6]
    examples.extend([example for example in negative_examples if example[4]][:6])
    examples.extend([example for example in negative_examples if not example[4]][:max(0, 12 - len(examples))])
    examples.extend(positive_examples[len(examples):12])
    return {'confidence_threshold': confidence, 'mask_iou_threshold': mask_iou,
            'overall': {'tp': tp, 'fp': fp, 'fn': fn, 'precision': precision, 'recall': recall, 'f1': f1},
            'per_class': per_class,
            'confusion_matrix': {'labels': ['background'] + [names[label] for label in sorted(names)],
                                 'counts': [[confusion[str(row)][str(column)] for column in matrix_labels]
                                            for row in matrix_labels]},
            'verified_negative_tiles': negative_tile_count,
            'negative_tiles_with_false_positives': negative_fp_tiles,
            'negative_false_positive_tile_rate': negative_fp_tiles / negative_tile_count if negative_tile_count else 0.0,
            'verified_negative_images': len(negative_sources),
            'negative_images_with_false_positives': len(negative_sources_with_fp),
            'negative_false_positive_image_rate': len(negative_sources_with_fp) / len(negative_sources) if negative_sources else 0.0}, examples


def save_reports(out, history, metrics, examples, names):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x = [row['step'] for row in history]
    fig, ax = plt.subplots(figsize=(10, 5))
    for key in ('loss', 'loss_classifier', 'loss_box_reg', 'loss_mask', 'loss_objectness', 'loss_rpn_box_reg'):
        values = [row.get(key) for row in history]
        if values and all(value is not None for value in values):
            ax.plot(x, values, label=key)
    ax.set(title='Training losses', xlabel='Step', ylabel='Loss')
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out / 'training_losses.png', dpi=140)
    plt.close(fig)

    class_names = list(metrics['per_class'])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for metric in ('precision', 'recall', 'f1'):
        axes[0].plot(class_names, [metrics['per_class'][name][metric] for name in class_names], marker='o', label=metric)
    axes[0].set_ylim(0, 1)
    axes[0].set_title('Validation mask metrics (IoU ≥ 0.5)')
    axes[0].tick_params(axis='x', rotation=25)
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()
    rate = metrics['negative_false_positive_image_rate']
    axes[1].bar(['Negative images\nwith detection', 'Negative images\nwithout detection'],
                [rate, 1 - rate if metrics['verified_negative_images'] else 0])
    axes[1].set_ylim(0, 1)
    axes[1].set_title(f"False positive rate on verified negatives (n={metrics['verified_negative_images']})")
    fig.tight_layout()
    fig.savefig(out / 'validation_metrics.png', dpi=140)
    plt.close(fig)

    matrix = metrics['confusion_matrix']
    matrix_values = matrix['counts']
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix_values, cmap='Blues')
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label='Liczba masek')
    ax.set_xticks(range(len(matrix['labels'])), matrix['labels'], rotation=35, ha='right')
    ax.set_yticks(range(len(matrix['labels'])), matrix['labels'])
    ax.set_xlabel('Klasa przewidziana')
    ax.set_ylabel('Klasa rzeczywista')
    ax.set_title('Macierz pomyłek masek (IoU ≥ 0.5)')
    limit = max(max(row) for row in matrix_values) if matrix_values else 0
    for row_index, row in enumerate(matrix_values):
        for column_index, value in enumerate(row):
            ax.text(column_index, row_index, str(value), ha='center', va='center',
                    color='white' if value > limit / 2 else 'black')
    fig.tight_layout()
    fig.savefig(out / 'confusion_matrix.png', dpi=160)
    plt.close(fig)

    if examples:
        cols = 4
        rows = math.ceil(len(examples) / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
        axes = list(axes.flat) if hasattr(axes, 'flat') else [axes]
        for ax, (sample, image, target, prediction, keep) in zip(axes, examples):
            rgb = image.permute(1, 2, 0).cpu().numpy()
            ax.imshow(rgb)
            ax.set_title(f"{sample['file_name']} ({sample['x']},{sample['y']})", fontsize=7)
            ax.axis('off')
            for mask in target['masks'].numpy():
                ax.contour(mask, levels=[0.5], colors=['lime'], linewidths=0.6)
            for pred_index in keep:
                mask = prediction['masks'][pred_index, 0].detach().cpu().numpy()
                ax.contour(mask, levels=[0.5], colors=['red'], linewidths=0.6)
        for ax in axes[len(examples):]:
            ax.axis('off')
        fig.suptitle('Green: ground truth; red: prediction (score ≥ 0.5)')
        fig.tight_layout()
        fig.savefig(out / 'validation_examples.png', dpi=120)
        plt.close(fig)


def prepare_instance_crops(filename, im, annotations, category_labels, category_names, output_dir,
                           tile_size=640, min_mask_area=1, orientation='exif'):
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
    p.add_argument('--verified-negative-ids', help='Comma-separated COCO image IDs manually checked to contain no insulators')
    p.add_argument('--verified-negative-files', help='Comma-separated paths relative to --images, manually checked to contain no insulators')
    p.add_argument('--allow-no-verified-negatives', action='store_true',
                   help='Train from fully annotated positive COCO images when no verified empty photos are available')
    p.add_argument('--limit', type=int, help='Optional cap on annotated source images; default uses all eligible images')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--validation-fraction', type=float, default=0.2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--orientation', choices=('exif', 'raw'), default='exif')
    p.add_argument('--tile-size', type=int, default=640)
    p.add_argument('--min-mask-area', type=int, default=32)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--coco-only', action='store_true')
    mode.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    if ((a.limit is not None and a.limit < 1) or not (1 <= a.epochs <= 10 and 1 <= a.threads <= 16)):
        p.error('Allowed: limit >=1 when provided; epochs 1..10; threads 1..16')
    if not (0.05 <= a.validation_fraction <= 0.5):
        p.error('validation-fraction must be between 0.05 and 0.5')
    if a.tile_size != 640:
        p.error('This package uses fixed 640x640 instance crops to match tile_images.py')
    if a.min_mask_area < 1:
        p.error('min-mask-area must be positive')
    if not a.coco_only and not a.images:
        p.error('--images is required')
    if not a.coco_only and not a.allow_no_verified_negatives and not (a.verified_negative_ids or a.verified_negative_files):
        p.error('Provide --verified-negative-ids or --verified-negative-files; unlabeled images are not assumed negative')
    if a.verified_negative_ids and a.verified_negative_files:
        p.error('Use only one of --verified-negative-ids or --verified-negative-files')
    if not (a.coco_only or a.check_only) and not a.out:
        p.error('--out is required for training')
    print('APP_STARTED', flush=True)
    images, rels, cats, anns, counts = read_coco(path(a.coco))
    ids = order_samples(anns, counts)
    if a.limit is not None:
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
    result_names = ['model.pt', 'training_metrics.json', 'selected_images.json',
                    'split_manifest.json', 'validation_metrics.json',
                    'training_losses.png', 'validation_metrics.png',
                    'confusion_matrix.png', 'validation_examples.png']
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
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)

    if a.verified_negative_ids:
        negative_items = [(image_id, rels[image_id]) for image_id in
                          read_verified_negative_ids(a.verified_negative_ids, root, images, rels, anns)]
    elif a.verified_negative_files:
        negative_items = read_verified_negative_files(a.verified_negative_files, root)
    else:
        negative_items = []
    pos_train_ids, pos_val_ids = split_images(ids, anns, a.validation_fraction, a.seed)
    negative_by_key = {str(key): rel for key, rel in negative_items}
    neg_order = list(negative_by_key)
    random.Random(a.seed).shuffle(neg_order)
    neg_val_count = max(1, round(len(neg_order) * a.validation_fraction))
    neg_val_count = min(len(neg_order) - 1, neg_val_count)
    neg_val_ids = set(neg_order[:neg_val_count])
    neg_train_ids = [image_id for image_id in neg_order if image_id not in neg_val_ids]

    with TemporaryDirectory(prefix='maskrcnn_tiles_') as work:
        work = Path(work)
        train_dir = work / 'train'
        val_dir = work / 'validation'
        neg_train_dir = work / 'negative_train'
        neg_val_dir = work / 'negative_validation'
        for directory in (train_dir, val_dir, neg_train_dir, neg_val_dir):
            directory.mkdir()
        train_positive, val_positive = [], []
        missing_images = []
        for subset, source_ids, destination, training in (
            ('train', pos_train_ids, train_dir, True), ('validation', pos_val_ids, val_dir, False)):
            for i in source_ids:
                filename = root.joinpath(*rels[i].parts)
                print(f'PREPARE_IMAGE split={subset} image_id={i} file={rels[i]}', flush=True)
                try:
                    image_annotations = [dict(ann) for ann in anns[i]]
                    if training:
                        prepared = prepare_instance_crops(
                            filename, images[i], image_annotations, category_labels, category_names,
                            destination, tile_size=a.tile_size, min_mask_area=a.min_mask_area,
                            orientation=a.orientation)
                        train_positive.extend(prepared)
                    else:
                        prepared = prepare_grid_tiles(
                            filename, i, rels[i], image_annotations, images[i], category_labels,
                            category_names, destination, tile_size=a.tile_size, orientation=a.orientation)
                        val_positive.extend(prepared)
                except FileNotFoundError:
                    missing_images.append({'image_id': i, 'file_name': str(rels[i]), 'split': subset})
                    print(f'SKIP_MISSING_IMAGE image_id={i} file={rels[i]}', flush=True)
        if not train_positive or not val_positive:
            raise ValueError('Positive training and validation tiles are both required; check images and split')

        neg_train_candidates, neg_val_samples = [], []
        for image_id in neg_train_ids:
            rel_name = negative_by_key[image_id]
            coordinates = image_tile_coordinates(root.joinpath(*rel_name.parts),
                                                 tile_size=a.tile_size, orientation=a.orientation)
            neg_train_candidates.extend((image_id, x, y) for x, y in coordinates)
        for image_id in sorted(neg_val_ids):
            rel_name = negative_by_key[image_id]
            neg_val_samples.extend(prepare_negative_tiles(
                root.joinpath(*rel_name.parts), image_id, rel_name, neg_val_dir,
                tile_size=a.tile_size, orientation=a.orientation))
        if not neg_val_samples and not a.allow_no_verified_negatives:
            raise ValueError('No validation tiles were generated from verified negative images')
        negative_budget = len(train_positive) // 3
        rng = random.Random(a.seed)
        selected_negative = rng.sample(neg_train_candidates, min(negative_budget, len(neg_train_candidates)))
        selected_by_image = defaultdict(list)
        for image_id, x, y in selected_negative:
            selected_by_image[image_id].append((x, y))
        train_negative_samples = []
        for image_id, coordinates in selected_by_image.items():
            rel_name = negative_by_key[image_id]
            train_negative_samples.extend(prepare_negative_tiles(
                root.joinpath(*rel_name.parts), image_id, rel_name, neg_train_dir,
                tile_size=a.tile_size, orientation=a.orientation, coordinates=coordinates))
        train_samples = train_positive + train_negative_samples
        rng.shuffle(train_samples)
        val_samples = val_positive + neg_val_samples
        tile_class_counts = Counter(class_name for sample in train_positive for class_name in sample['classes'])
        print(
            f'CROP_DATA_OK train_positive={len(train_positive)} train_negative={len(train_negative_samples)} '
            f'validation_positive_tiles={len(val_positive)} validation_negative_tiles={len(neg_val_samples)} '
            f'negative_sampling=max_1_per_3_positive classes={dict(tile_class_counts)}', flush=True)
        if a.check_only:
            return

        cfg = {'num_classes': len(cats) + 1, 'min_size': 384, 'max_size': 640,
               'crop_size': a.tile_size, 'inference_tile_overlap': 128}
        model = maskrcnn_resnet50_fpn(
            weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT,
            min_size=cfg['min_size'], max_size=cfg['max_size'])
        box_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(box_features, cfg['num_classes'])
        mask_features = model.roi_heads.mask_predictor.conv5_mask.in_channels
        model.roi_heads.mask_predictor = MaskRCNNPredictor(mask_features, 256, cfg['num_classes'])
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
        history = []
        total = a.epochs * len(train_samples)
        print(f'TRAINING_STARTED architecture=maskrcnn_resnet50_fpn device=cpu '
              f'crop_size={a.tile_size} crops={len(train_samples)} steps={total}', flush=True)
        for epoch in range(1, a.epochs + 1):
            for sample in train_samples:
                with Image.open(sample['image_path']) as image_file:
                    x = pil_to_tensor(image_file.convert('RGB')).float() / 255.0
                target = target_for_sample(sample, torch, pil_to_tensor)
                opt.zero_grad(set_to_none=True)
                losses = model([x], [target])
                loss = sum(losses.values())
                if not torch.isfinite(loss).item():
                    raise RuntimeError(f"Non-finite training loss at tile={sample['tile_id']}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
                opt.step()
                row = {'step': len(history) + 1, 'epoch': epoch,
                       'source_image_id': sample['source_id'], 'crop_id': sample['tile_id'],
                       'loss': loss.item(), **{key: value.item() for key, value in losses.items()}}
                history.append(row)
                print(f"TRAIN_STEP_OK step={row['step']}/{total} epoch={epoch} "
                      f"image_id={sample['source_id']} tile_id={sample['tile_id']} "
                      f"loss={row['loss']:.5f} mask_loss={row['loss_mask']:.5f}", flush=True)

        print('VALIDATION_STARTED', flush=True)
        val_metrics, examples = evaluate(model, val_samples, names, torch, pil_to_tensor)
        summary = {
            'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__),
            'epochs': a.epochs, 'train_source_image_count': len(pos_train_ids) + len(neg_train_ids),
            'validation_source_image_count': len(pos_val_ids) + len(neg_val_ids),
            'train_crop_count': len(train_samples), 'positive_crop_count': len(train_positive),
            'negative_crop_count': len(train_negative_samples), 'validation_tile_count': len(val_samples),
            'class_crop_counts': dict(tile_class_counts), 'architecture': 'maskrcnn_resnet50_fpn',
            'initial_weights': 'COCO pretrained; dataset-specific prediction heads initialized randomly',
            'crop_size': a.tile_size, 'inference_tile_overlap': 128, 'seed': a.seed,
            'validation_fraction': a.validation_fraction, 'negative_per_positive_max': 1 / 3,
            'orientation': a.orientation, 'steps': history,
        }
        split_manifest = {
            'seed': a.seed, 'validation_fraction': a.validation_fraction,
            'positive_train': [{'image_id': i, 'file_name': str(rels[i])} for i in pos_train_ids],
            'positive_validation': [{'image_id': i, 'file_name': str(rels[i])} for i in pos_val_ids],
            'verified_negative_train': [{'image_id': i if isinstance(i, int) else None,
                                         'file_name': str(negative_by_key[i])} for i in neg_train_ids],
            'verified_negative_validation': [{'image_id': i if isinstance(i, int) else None,
                                              'file_name': str(negative_by_key[i])} for i in sorted(neg_val_ids)],
            'unlabeled_not_verified_as_negative': True,
        }
        manifest = [{'crop_id': sample['tile_id'], 'source_image_id': sample['source_id'],
                     'file_name': sample['file_name'], 'x': sample['x'], 'y': sample['y'],
                     'classes': sample['classes']} for sample in train_samples]
        local = work / 'artifacts'
        local.mkdir()
        torch.save({'model_state_dict': model.state_dict(), 'architecture': summary['architecture'],
                    'model_config': cfg, 'label_to_name': names, 'orientation': a.orientation,
                    'torch': summary['torch'], 'torchvision': summary['torchvision']}, local / 'model.pt')
        (local / 'selected_images.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        (local / 'training_metrics.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
        (local / 'split_manifest.json').write_text(json.dumps(split_manifest, indent=2), encoding='utf-8')
        (local / 'validation_metrics.json').write_text(json.dumps(val_metrics, indent=2, allow_nan=False), encoding='utf-8')
        save_reports(local, history, val_metrics, examples, names)
        for name in result_names:
            artifact = local / name
            if artifact.exists():
                print(f'UPLOAD {name}', flush=True)
                publish(artifact, out / name)
    print(f'OUTPUT_SAVED {a.out}', flush=True)


if __name__ == '__main__':
    main()
