"""Train a full-image pole-head Faster R-CNN detector from bbox COCO data.

The source photos stay at their original resolution on disk. Torchvision applies
the same internal resize during training and validation. Validation predictions
are mapped back onto and saved over each complete original photo.
"""

import argparse
import copy
import json
import math
import random
import shutil
from collections import defaultdict
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory


def path(value):
    if value.startswith('gs://'):
        rel = PurePosixPath(value[5:])
        if not rel.parts or rel.is_absolute() or '..' in rel.parts:
            raise ValueError(f'Invalid GCS URI: {value}')
        return Path('/gcs').joinpath(*rel.parts)
    return Path(value)


def load_coco(coco_file, images_root, image_id_offset=0):
    data = json.loads(coco_file.read_text(encoding='utf-8-sig'))
    categories = {int(row['id']): row['name'] for row in data.get('categories', [])}
    target_categories = [cid for cid, name in categories.items() if name == 'GORA_SLUPA']
    if len(target_categories) != 1:
        raise ValueError(f"Expected exactly one 'GORA_SLUPA' category; found {target_categories}")
    target_category = target_categories[0]
    images = {}
    for row in data.get('images', []):
        image_id = int(row['id']) + image_id_offset
        rel = PurePosixPath(row['file_name'].replace('\\', '/'))
        if not rel.parts or rel.is_absolute() or '..' in rel.parts or ':' in str(rel):
            raise ValueError(f'COCO file_name must be relative: {rel}')
        width, height = int(row['width']), int(row['height'])
        if width < 1 or height < 1:
            raise ValueError(f'Invalid image dimensions: {row}')
        filename = images_root.joinpath(*rel.parts)
        if not filename.is_file():
            raise FileNotFoundError(f'Missing image for COCO ID {image_id}: {filename}')
        images[image_id] = {'id': image_id, 'file_name': str(rel), 'path': filename,
                            'width': width, 'height': height, 'boxes': []}
    if not images:
        raise ValueError(f'No images found in COCO file: {coco_file}')

    annotation_ids = set()
    for ann in data.get('annotations', []):
        ann_id = ann.get('id')
        if ann_id in annotation_ids:
            raise ValueError(f'Duplicate COCO annotation ID: {ann_id}')
        annotation_ids.add(ann_id)
        if int(ann['category_id']) != target_category:
            continue
        image_id = int(ann['image_id']) + image_id_offset
        if image_id not in images:
            raise ValueError(f'Annotation {ann_id} references missing image {image_id}')
        bbox = ann.get('bbox')
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError(f'Annotation {ann_id} has invalid bbox')
        x, y, width, height = [float(v) for v in bbox]
        image = images[image_id]
        if not all(math.isfinite(v) for v in (x, y, width, height)) or width <= 0 or height <= 0:
            raise ValueError(f'Annotation {ann_id} has invalid bbox values')
        if x < 0 or y < 0 or x + width > image['width'] + 2 or y + height > image['height'] + 2:
            raise ValueError(f'Annotation {ann_id} bbox is outside image dimensions')
        images[image_id]['boxes'].append([max(0.0, x), max(0.0, y),
                                          min(float(image['width']), x + width),
                                          min(float(image['height']), y + height)])
    if not any(row['boxes'] for row in images.values()):
        raise ValueError(f'No GORA_SLUPA boxes found in COCO file: {coco_file}')
    return images


def split_ids(images, fraction, seed):
    positives = [image_id for image_id, row in images.items() if row['boxes']]
    negatives = [image_id for image_id, row in images.items() if not row['boxes']]
    rng = random.Random(seed)
    rng.shuffle(positives)
    rng.shuffle(negatives)
    val_count = min(len(positives) - 1, max(1, round(len(positives) * fraction)))
    val_ids = positives[:val_count]
    if len(negatives) >= 2:
        negative_val_count = min(len(negatives) - 1, max(1, round(len(negatives) * fraction)))
        val_ids += negatives[:negative_val_count]
    train_ids = [image_id for image_id in positives[val_count:]]
    if len(negatives) >= 2:
        train_ids += negatives[negative_val_count:]
    elif negatives:
        train_ids += negatives
    val_ids = sorted(val_ids)
    train_ids = sorted(train_ids)
    return train_ids, val_ids


def to_tensor(image, torch, pil_to_tensor):
    # Keep one image per step; avoid retaining high-resolution float tensors.
    return pil_to_tensor(image.convert('RGB')).to(dtype=torch.float32).div_(255.0)


def make_model(torchvision, min_size, max_size):
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.rpn import AnchorGenerator, RPNHead

    # GORA_SLUPA boxes can be very wide and shallow, unlike default COCO anchors.
    anchors = AnchorGenerator(
        sizes=((32, 64, 128, 256, 512),) * 5,
        aspect_ratios=((0.1, 0.2, 0.5, 1.0, 2.0),) * 5,
    )
    # First load the COCO checkpoint with its original 3-anchor RPN head.
    # Then install our 5-anchor proposal generator and a matching fresh RPN head.
    model = fasterrcnn_resnet50_fpn(
        weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
        min_size=min_size,
        max_size=max_size,
        box_detections_per_img=300,
        box_score_thresh=0.001,
    )
    model.rpn.anchor_generator = anchors
    model.rpn.head = RPNHead(model.backbone.out_channels, anchors.num_anchors_per_location()[0])
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
    return model


def target_for(image_row, torch):
    boxes = torch.tensor(image_row['boxes'], dtype=torch.float32).reshape(-1, 4)
    count = len(boxes)
    return {
        'boxes': boxes,
        'labels': torch.ones((count,), dtype=torch.int64),
        'image_id': torch.tensor([image_row['id']], dtype=torch.int64),
        'area': (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]),
        'iscrowd': torch.zeros((count,), dtype=torch.int64),
    }


def iou_xyxy(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-12, area_a + area_b - inter)


def nms_boxes(candidates, nms_threshold):
    kept = []
    for candidate in sorted(candidates, key=lambda item: item['score'], reverse=True):
        if all(iou_xyxy(candidate['box'], previous['box']) <= nms_threshold for previous in kept):
            kept.append(candidate)
    return kept


def score_image(prediction, image_row, score_threshold, iou_threshold, nms_threshold=0.35):
    candidates = []
    raw_boxes = prediction['boxes']
    raw_scores = prediction['scores']
    boxes = raw_boxes.tolist() if hasattr(raw_boxes, 'tolist') else raw_boxes
    scores = raw_scores.tolist() if hasattr(raw_scores, 'tolist') else raw_scores
    for box, score in zip(boxes, scores):
        if score >= score_threshold:
            candidates.append({'box': [float(v) for v in box], 'score': float(score)})
    candidates = nms_boxes(candidates, nms_threshold)
    ground_truth = image_row['boxes']
    matched = set()
    for pred in candidates:
        overlaps = [(iou_xyxy(pred['box'], gt), index) for index, gt in enumerate(ground_truth)
                    if index not in matched]
        best_iou, best_index = max(overlaps, default=(0.0, None))
        if best_iou >= iou_threshold:
            pred['matched_gt'] = best_index
            pred['iou'] = best_iou
            matched.add(best_index)
        else:
            pred['matched_gt'] = None
            pred['iou'] = best_iou
    tp = len(matched)
    fp = len(candidates) - tp
    fn = len(ground_truth) - tp
    return {'tp': tp, 'fp': fp, 'fn': fn, 'predictions': candidates,
            'ground_truth_count': len(ground_truth)}


def evaluate(model, image_ids, images, torch, pil_to_tensor, threshold, iou_threshold, nms_threshold=0.35):
    raw = evaluate_raw(model, image_ids, images, torch, pil_to_tensor)
    return {image_id: score_image(prediction, images[image_id], threshold, iou_threshold, nms_threshold)
            for image_id, prediction in raw.items()}


def evaluate_raw(model, image_ids, images, torch, pil_to_tensor):
    from PIL import Image
    model.eval()
    results = {}
    with torch.inference_mode():
        for index, image_id in enumerate(image_ids, start=1):
            row = images[image_id]
            with Image.open(row['path']) as source:
                tensor = to_tensor(source, torch, pil_to_tensor)
            prediction = model([tensor])[0]
            results[image_id] = {'boxes': prediction['boxes'].cpu().tolist(),
                                 'scores': prediction['scores'].cpu().tolist()}
            del tensor, prediction
            print(f'VALIDATION_IMAGE_OK {index}/{len(image_ids)} id={image_id}', flush=True)
    return results


def summarize(results, images):
    tp = sum(row['tp'] for row in results.values())
    fp = sum(row['fp'] for row in results.values())
    fn = sum(row['fn'] for row in results.values())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    confusion = [[0, fp], [fn, tp]]  # rows: actual background/object; columns: predicted background/object
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': precision, 'recall': recall,
            'f1': f1, 'ground_truth_objects': tp + fn,
            'validation_images': len(images), 'confusion_matrix': {
                'labels': ['background', 'GORA_SLUPA'], 'counts': confusion,
                'note': 'True negatives are not defined for object-level detection.'}}


def save_validation_images(results, images, folder):
    from PIL import Image, ImageDraw, ImageFont
    folder.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    for image_id, metrics in results.items():
        row = images[image_id]
        with Image.open(row['path']) as source:
            canvas = source.convert('RGB')
        draw = ImageDraw.Draw(canvas)
        line_width = max(3, round(max(canvas.size) / 3000))
        for gt in row['boxes']:
            draw.rectangle(gt, outline=(0, 230, 70), width=line_width)
        for pred in metrics['predictions']:
            box = pred['box']
            color = (255, 40, 40) if pred['matched_gt'] is None else (30, 190, 255)
            draw.rectangle(box, outline=color, width=line_width)
            label = f"GORA_SLUPA {pred['score']:.2f}"
            draw.text((box[0], max(0, box[1] - 18)), label, fill=color,
                      stroke_width=2, stroke_fill=(0, 0, 0), font=font)
        output = folder / f"{Path(row['file_name']).stem}_id{image_id}_validation.jpg"
        canvas.save(output, quality=94, subsampling=0)
        canvas.close()


def save_reports(out, history, threshold_metrics, selected_threshold, validation_results,
                 epoch_validation_history, images, validation_ids, score_threshold, iou_threshold):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    summary = summarize(validation_results, validation_ids)
    (out / 'validation_metrics.json').write_text(
        json.dumps({'score_threshold': score_threshold, 'iou_threshold': iou_threshold,
                    'selected_threshold_for_zero_fn_on_validation': selected_threshold,
                    'thresholds': threshold_metrics,
                    'per_image': {str(i): {'file_name': images[i]['file_name'], **r}
                                  for i, r in validation_results.items()},
                    'summary_at_configured_threshold': summary,
                    'epoch_history': epoch_validation_history},
                   indent=2, allow_nan=False), encoding='utf-8')

    split = {'validation_image_ids': validation_ids,
             'validation_images': [{'image_id': i, 'file_name': images[i]['file_name']}
                                   for i in validation_ids],
             'training_image_count': len(images) - len(validation_ids),
             'validation_image_count': len(validation_ids)}
    (out / 'split_manifest.json').write_text(json.dumps(split, indent=2), encoding='utf-8')

    steps = [x['step'] for x in history]
    losses = [x['loss'] for x in history]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(steps, losses, alpha=0.25, label='step loss')
    if len(losses) >= 20:
        window = min(50, max(5, len(losses) // 20))
        smoothed = [sum(losses[max(0, i-window+1):i+1]) / len(losses[max(0, i-window+1):i+1])
                    for i in range(len(losses))]
        ax.plot(steps, smoothed, label=f'moving average ({window})')
    ax.set(title='Pole detector training loss', xlabel='Step', ylabel='Loss')
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'training_losses.png', dpi=150)
    plt.close(fig)

    thresholds = [item['score_threshold'] for item in threshold_metrics]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(thresholds, [item['recall'] for item in threshold_metrics], marker='o', label='recall')
    ax.plot(thresholds, [item['precision'] for item in threshold_metrics], marker='o', label='precision')
    ax.plot(thresholds, [item['f1'] for item in threshold_metrics], marker='o', label='F1')
    ax.set(title=f'Full-image validation metrics (IoU >= {iou_threshold})',
           xlabel='Confidence threshold', ylabel='Metric', ylim=(0, 1.02))
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'validation_thresholds.png', dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    epochs = [item['epoch'] for item in epoch_validation_history]
    ax.plot(epochs, [item['recall'] for item in epoch_validation_history], marker='o', label='recall')
    ax.plot(epochs, [item['precision'] for item in epoch_validation_history], marker='o', label='precision')
    ax.plot(epochs, [item['fp'] for item in epoch_validation_history], marker='s', label='false positives')
    ax.plot(epochs, [item['fn'] for item in epoch_validation_history], marker='x', label='false negatives')
    ax.set(title=f'Full-image validation by epoch (score >= {score_threshold})',
           xlabel='Epoch', ylabel='Metric / count')
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'validation_by_epoch.png', dpi=150)
    plt.close(fig)

    counts = summary['confusion_matrix']['counts']
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(counts, cmap='Blues')
    labels = ['background', 'GORA_SLUPA']
    ax.set_xticks(range(2), labels=labels, rotation=20)
    ax.set_yticks(range(2), labels=labels)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(f'Object detection confusion matrix (score ≥ {score_threshold})')
    for y in range(2):
        for x in range(2):
            ax.text(x, y, str(counts[y][x]), ha='center', va='center',
                    color='white' if counts[y][x] > max(1, max(map(max, counts)) * 0.55) else 'black')
    fig.tight_layout()
    fig.savefig(out / 'confusion_matrix.png', dpi=160)
    plt.close(fig)


def publish(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open('rb') as src, destination.open('wb') as dst:
        shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)


def main():
    parser = argparse.ArgumentParser(description='Train full-image Faster R-CNN for GORA_SLUPA COCO boxes')
    parser.add_argument('--coco', required=True, help='COCO bbox JSON')
    parser.add_argument('--images', required=True, help='Dataset root; COCO file_name paths are relative to it')
    parser.add_argument('--out', required=True, help='New output directory/prefix')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--validation-fraction', type=float, default=0.2)
    parser.add_argument('--score-threshold', type=float, default=0.05,
                        help='Low inference threshold to favor recall over precision')
    parser.add_argument('--iou-threshold', type=float, default=0.5)
    parser.add_argument('--nms-iou', type=float, default=0.35)
    parser.add_argument('--coco-extra', help='Optional COCO JSON for a new annotation batch')
    parser.add_argument('--images-extra', help='Image root for --coco-extra')
    parser.add_argument('--min-size', type=int, default=1536)
    parser.add_argument('--max-size', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error('--epochs and --threads must be positive')
    if not 0.05 <= args.validation_fraction <= 0.5:
        parser.error('--validation-fraction must be between 0.05 and 0.5')
    if not 0 < args.score_threshold < 1 or not 0 < args.iou_threshold <= 1 or not 0 < args.nms_iou < 1:
        parser.error('thresholds must be between 0 and 1')
    if bool(args.coco_extra) != bool(args.images_extra):
        parser.error('--coco-extra and --images-extra must be provided together')
    if args.min_size < 320 or args.max_size < args.min_size:
        parser.error('invalid --min-size/--max-size')

    print('APP_STARTED task=train-pole', flush=True)
    coco_file = path(args.coco)
    images_root = path(args.images)
    output = path(args.out)
    images = load_coco(coco_file, images_root)
    if args.coco_extra:
        offset = max(images) + 1
        images.update(load_coco(path(args.coco_extra), path(args.images_extra), offset))
    if sum(bool(row['boxes']) for row in images.values()) < 2:
        raise ValueError('Combined datasets need at least two annotated GORA_SLUPA images')
    image_ids = sorted(images)
    train_ids, val_ids = split_ids(images, args.validation_fraction, args.seed)
    print(f'DATA_OK images={len(images)} train={len(train_ids)} validation={len(val_ids)} '
          f'boxes={sum(len(row["boxes"]) for row in images.values())}', flush=True)

    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f'Output prefix must be new or empty: {output}')

    import torch
    import torchvision
    from PIL import Image
    from torchvision.transforms.functional import pil_to_tensor
    Image.MAX_IMAGE_PIXELS = 120_000_000
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(args.threads)

    model = make_model(torchvision, args.min_size, args.max_size)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0025, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, args.epochs // 3), gamma=0.3)
    history = []
    epoch_validation_history = []
    best_key = None
    best_epoch = 0
    best_checkpoint = output / 'best_model_internal.pt'
    thresholds = [0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5]
    print(f'TRAINING_STARTED architecture=fasterrcnn_resnet50_fpn device=cpu '
          f'full_images={len(train_ids)} epochs={args.epochs} steps={len(train_ids)*args.epochs} '
          f'transform_min_size={args.min_size} max_size={args.max_size}', flush=True)

    from PIL import Image
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_ids = list(train_ids)
        random.Random(args.seed + epoch).shuffle(epoch_ids)
        for image_index, image_id in enumerate(epoch_ids, start=1):
            row = images[image_id]
            with Image.open(row['path']) as source:
                tensor = to_tensor(source, torch, pil_to_tensor)
            target = target_for(row, torch)
            optimizer.zero_grad(set_to_none=True)
            losses = model([tensor], [target])
            loss = sum(losses.values())
            if not torch.isfinite(loss).item():
                raise RuntimeError(f'Non-finite loss at epoch={epoch}, image_id={image_id}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
            optimizer.step()
            history.append({'step': len(history) + 1, 'epoch': epoch, 'image_id': image_id,
                            'loss': loss.item(), **{key: value.item() for key, value in losses.items()}})
            print(f'TRAIN_STEP_OK epoch={epoch}/{args.epochs} image={image_index}/{len(epoch_ids)} '
                  f'id={image_id} loss={loss.item():.5f}', flush=True)
            del tensor, target, losses, loss
        scheduler.step()

        print(f'VALIDATION_STARTED epoch={epoch}', flush=True)
        val_results = evaluate(model, val_ids, images, torch, pil_to_tensor,
                               args.score_threshold, args.iou_threshold, args.nms_iou)
        summary = summarize(val_results, val_ids)
        epoch_validation_history.append({'epoch': epoch, **summary})
        # Choose checkpoints by recall first, then fewer false positives, then F1.
        key = (summary['recall'], -summary['fn'], -summary['fp'], summary['f1'])
        print(f'VALIDATION_EPOCH_OK epoch={epoch} tp={summary["tp"]} fp={summary["fp"]} '
              f'fn={summary["fn"]} precision={summary["precision"]:.4f} '
              f'recall={summary["recall"]:.4f} f1={summary["f1"]:.4f}', flush=True)
        if best_key is None or key > best_key:
            best_key = key
            best_epoch = epoch
            torch.save({'model_state_dict': copy.deepcopy(model.state_dict()),
                        'architecture': 'fasterrcnn_resnet50_fpn',
                        'model_config': {'num_classes': 2, 'min_size': args.min_size,
                                         'max_size': args.max_size,
                                         'anchor_sizes': [[32, 64, 128, 256, 512]] * 5,
                                         'anchor_aspect_ratios': [[0.1, 0.2, 0.5, 1.0, 2.0]] * 5},
                        'label_to_name': {'1': 'GORA_SLUPA'},
                        'score_threshold': args.score_threshold, 'iou_threshold': args.iou_threshold,
                        'epoch': epoch, 'torch': str(torch.__version__),
                        'torchvision': str(torchvision.__version__)}, best_checkpoint)
            print(f'BEST_MODEL_SAVED epoch={epoch} recall={summary["recall"]:.4f} '
                  f'fp={summary["fp"]}', flush=True)

    checkpoint = torch.load(best_checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    raw_validation = evaluate_raw(model, val_ids, images, torch, pil_to_tensor)
    threshold_metrics = []
    results_by_threshold = {}
    for threshold in thresholds:
        rows = {image_id: score_image(prediction, images[image_id], threshold,
                                      args.iou_threshold, args.nms_iou)
                for image_id, prediction in raw_validation.items()}
        metric = summarize(rows, val_ids)
        threshold_metrics.append({'score_threshold': threshold, **metric})
        results_by_threshold[threshold] = rows
    best_validation_results = results_by_threshold.get(args.score_threshold)
    if best_validation_results is None:
        best_validation_results = {image_id: score_image(prediction, images[image_id],
                                    args.score_threshold, args.iou_threshold, args.nms_iou)
                                   for image_id, prediction in raw_validation.items()}

    zero_fn_thresholds = [row['score_threshold'] for row in threshold_metrics if row['fn'] == 0]
    selected_threshold = max(zero_fn_thresholds) if zero_fn_thresholds else args.score_threshold
    print(f'VALIDATION_ZERO_FN_THRESHOLD score={selected_threshold} '
          f'found={bool(zero_fn_thresholds)}', flush=True)

    with TemporaryDirectory(prefix='pole_detector_results_') as temporary:
        local = Path(temporary)
        torch.save(checkpoint, local / 'model.pt')
        training_metrics = {'epochs_requested': args.epochs, 'best_epoch_by_recall': best_epoch,
                            'dataset_sources': [args.coco] + ([args.coco_extra] if args.coco_extra else []),
                            'train_images': len(train_ids), 'validation_images': len(val_ids),
                            'total_images': len(images), 'total_boxes': sum(len(r['boxes']) for r in images.values()),
                            'architecture': checkpoint['architecture'], 'initial_weights': 'COCO pretrained',
                            'internal_resize': {'min_size': args.min_size, 'max_size': args.max_size},
                            'cpu_threads_per_machine': args.threads,
                            'seed': args.seed, 'steps': history}
        (local / 'training_metrics.json').write_text(json.dumps(training_metrics, indent=2, allow_nan=False), encoding='utf-8')
        save_reports(local, history, threshold_metrics, selected_threshold, best_validation_results,
                     epoch_validation_history, images, val_ids, args.score_threshold, args.iou_threshold)
        examples_dir = local / 'validation_examples'
        save_validation_images(best_validation_results, images, examples_dir)
        for name in ('model.pt', 'training_metrics.json', 'validation_metrics.json', 'split_manifest.json',
                     'training_losses.png', 'validation_thresholds.png',
                     'validation_by_epoch.png', 'confusion_matrix.png'):
            publish(local / name, output / name)
        for example in examples_dir.iterdir():
            publish(example, output / 'validation_examples' / example.name)
    best_checkpoint.unlink(missing_ok=True)
    print(f'OUTPUT_SAVED {args.out}', flush=True)


if __name__ == '__main__':
    main()
