"""Re-evaluate a saved pole detector with confidence and duplicate-box suppression."""
import argparse
import json
from pathlib import Path

from train_pole_detector import iou_xyxy, path, score_image, summarize


def build_model(checkpoint, torch):
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.rpn import AnchorGenerator, RPNHead

    cfg = checkpoint['model_config']
    model = fasterrcnn_resnet50_fpn(
        weights=None, weights_backbone=None,
        min_size=cfg['min_size'], max_size=cfg['max_size'],
        box_detections_per_img=300, box_score_thresh=0.001,
    )
    sizes = tuple(tuple(values) for values in cfg['anchor_sizes'])
    ratios = tuple(tuple(values) for values in cfg['anchor_aspect_ratios'])
    anchors = AnchorGenerator(sizes=sizes, aspect_ratios=ratios)
    model.rpn.anchor_generator = anchors
    model.rpn.head = RPNHead(model.backbone.out_channels, anchors.num_anchors_per_location()[0])
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, cfg['num_classes'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


def suppress(prediction, nms_threshold, torch, nms):
    boxes = prediction['boxes']
    scores = prediction['scores']
    keep = nms(boxes, scores, nms_threshold)
    return {'boxes': boxes[keep].cpu().tolist(), 'scores': scores[keep].cpu().tolist()}


def infer_all(model, rows, torch, pil_to_tensor, nms, nms_threshold, threads):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = 120_000_000
    model.eval()
    outputs = {}
    with torch.inference_mode():
        for index, row in enumerate(rows, start=1):
            with Image.open(row['path']) as source:
                tensor = pil_to_tensor(source.convert('RGB')).to(torch.float32).div_(255.0)
            prediction = model([tensor])[0]
            outputs[row['id']] = suppress(prediction, nms_threshold, torch, nms)
            del tensor, prediction
            print(f'PREDICTION_OK {index}/{len(rows)} image_id={row["id"]} '
                  f'boxes_after_nms={len(outputs[row["id"]]["scores"])}', flush=True)
    return outputs


def draw_previews(rows, predictions, threshold, iou_threshold, out_dir):
    from PIL import Image, ImageDraw, ImageFont
    out_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    metrics = {}
    for row in rows:
        result = score_image(predictions[row['id']], row, threshold, iou_threshold)
        metrics[row['id']] = result
        with Image.open(row['path']) as source:
            canvas = source.convert('RGB')
        draw = ImageDraw.Draw(canvas)
        width = max(3, round(max(canvas.size) / 3000))
        for box in row['boxes']:
            draw.rectangle(box, outline=(0, 230, 70), width=width)
        for item in result['predictions']:
            box = item['box']
            color = (255, 40, 40) if item['matched_gt'] is None else (30, 190, 255)
            draw.rectangle(box, outline=color, width=width)
            draw.text((box[0], max(0, box[1] - 18)), f"GORA_SLUPA {item['score']:.2f}",
                      fill=color, stroke_width=2, stroke_fill=(0, 0, 0), font=font)
        target = out_dir / f"{Path(row['file_name']).stem}_id{row['id']}_nms_validation.jpg"
        canvas.save(target, quality=94, subsampling=0)
        canvas.close()
    return metrics


def publish(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open('rb') as src, destination.open('wb') as dst:
        while chunk := src.read(4 * 1024 * 1024):
            dst.write(chunk)


def main():
    parser = argparse.ArgumentParser(description='Re-evaluate saved pole model with NMS, without retraining')
    parser.add_argument('--model', required=True)
    parser.add_argument('--coco', required=True)
    parser.add_argument('--images', required=True)
    parser.add_argument('--split-manifest', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--score-threshold', type=float, default=0.05)
    parser.add_argument('--nms-iou', type=float, default=0.35)
    parser.add_argument('--match-iou', type=float, default=0.5)
    parser.add_argument('--thresholds', default='0.01,0.025,0.05,0.075,0.1,0.15,0.2,0.3,0.5')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if not (0 < args.score_threshold < 1 and 0 < args.nms_iou < 1 and 0 < args.match_iou <= 1):
        parser.error('confidence and IoU thresholds must be between 0 and 1')
    thresholds = sorted({float(value) for value in args.thresholds.split(',')})
    if any(not 0 < value < 1 for value in thresholds):
        parser.error('--thresholds must be comma-separated values between 0 and 1')

    import torch
    from PIL import Image
    from torchvision.ops import nms
    from torchvision.transforms.functional import pil_to_tensor
    Image.MAX_IMAGE_PIXELS = 120_000_000
    torch.set_num_threads(args.threads)
    model_path = path(args.model)
    coco_path = path(args.coco)
    images_root = path(args.images)
    out = path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Choose a new empty --out prefix: {out}')

    coco = json.loads(coco_path.read_text(encoding='utf-8-sig'))
    image_rows = {int(row['id']): row for row in coco['images']}
    annotations = {}
    category_ids = {int(cat['id']) for cat in coco['categories'] if cat['name'] == 'GORA_SLUPA'}
    for ann in coco['annotations']:
        if int(ann['category_id']) not in category_ids:
            continue
        image_id = int(ann['image_id'])
        x, y, width, height = [float(v) for v in ann['bbox']]
        annotations.setdefault(image_id, []).append([x, y, x + width, y + height])
    split = json.loads(path(args.split_manifest).read_text(encoding='utf-8-sig'))
    val_rows = split.get('validation_images')
    if not val_rows:
        raise ValueError('split_manifest.json has no validation_images list')
    rows = []
    for item in val_rows:
        image_id = int(item['image_id'])
        coco_row = image_rows[image_id]
        rel = Path(coco_row['file_name'].replace('\\', '/'))
        filename = images_root.joinpath(*rel.parts)
        if not filename.is_file():
            raise FileNotFoundError(filename)
        rows.append({'id': image_id, 'file_name': coco_row['file_name'], 'path': filename,
                     'boxes': annotations.get(image_id, [])})
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    model = build_model(checkpoint, torch)
    print(f'PREDICTION_STARTED validation_images={len(rows)} nms_iou={args.nms_iou}', flush=True)
    predictions = infer_all(model, rows, torch, pil_to_tensor, nms, args.nms_iou, args.threads)

    out.mkdir(parents=True, exist_ok=True)
    all_threshold_metrics = []
    selected_results = None
    for threshold in thresholds:
        per_image = {row['id']: score_image(predictions[row['id']], row, threshold, args.match_iou)
                     for row in rows}
        summary = summarize(per_image, rows)
        all_threshold_metrics.append({'score_threshold': threshold, **summary})
        if abs(threshold - args.score_threshold) < 1e-8:
            selected_results = per_image
    if selected_results is None:
        selected_results = {row['id']: score_image(predictions[row['id']], row,
                           args.score_threshold, args.match_iou) for row in rows}
    zero_fn = [row['score_threshold'] for row in all_threshold_metrics if row['fn'] == 0]
    per_image = draw_previews(rows, predictions, args.score_threshold, args.match_iou,
                              out / 'validation_examples')
    metrics = {'model': str(args.model), 'nms_iou': args.nms_iou,
               'score_threshold': args.score_threshold, 'match_iou': args.match_iou,
               'best_threshold_with_zero_fn_on_validation': max(zero_fn) if zero_fn else None,
               'thresholds': all_threshold_metrics,
               'summary': summarize(per_image, rows),
               'per_image': {str(key): {'file_name': next(r['file_name'] for r in rows if r['id'] == key), **value}
                             for key, value in per_image.items()}}
    (out / 'validation_metrics_nms.json').write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding='utf-8')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 7))
    matrix = metrics['summary']['confusion_matrix']['counts']
    ax.imshow(matrix, cmap='Blues')
    labels = ['background', 'GORA_SLUPA']
    ax.set_xticks(range(2), labels=labels, rotation=20)
    ax.set_yticks(range(2), labels=labels)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(f'Object detection confusion matrix after NMS (score >= {args.score_threshold})')
    for y in range(2):
        for x in range(2):
            ax.text(x, y, str(matrix[y][x]), ha='center', va='center')
    fig.tight_layout()
    fig.savefig(out / 'confusion_matrix_nms.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    xs = [item['score_threshold'] for item in all_threshold_metrics]
    ax.plot(xs, [item['recall'] for item in all_threshold_metrics], marker='o', label='recall')
    ax.plot(xs, [item['precision'] for item in all_threshold_metrics], marker='o', label='precision')
    ax.plot(xs, [item['fp'] for item in all_threshold_metrics], marker='s', label='false positives')
    ax.plot(xs, [item['fn'] for item in all_threshold_metrics], marker='x', label='false negatives')
    ax.set_xlabel('Confidence threshold')
    ax.set_title(f'Validation after NMS IoU={args.nms_iou}')
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'validation_thresholds_nms.png', dpi=150)
    plt.close(fig)

    print(f'VALIDATION_NMS_OK tp={metrics["summary"]["tp"]} fp={metrics["summary"]["fp"]} '
          f'fn={metrics["summary"]["fn"]} precision={metrics["summary"]["precision"]:.4f} '
          f'recall={metrics["summary"]["recall"]:.4f}', flush=True)
    print(f'OUTPUT_SAVED {args.out}', flush=True)


if __name__ == '__main__':
    main()
