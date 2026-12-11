"""Run an existing Mask R-CNN checkpoint on its holdout photos and save overlays."""
import argparse
import json
import math
import time
from pathlib import Path, PurePosixPath

from train import path, tile_starts


def load_model(checkpoint_path, torch):
    from torchvision.models.detection import maskrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    cfg = checkpoint['model_config']
    model = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None,
                                  min_size=cfg['min_size'], max_size=cfg['max_size'])
    box_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(box_features, cfg['num_classes'])
    mask_features = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(mask_features, 256, cfg['num_classes'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    names = {int(key): value for key, value in checkpoint['label_to_name'].items()}
    return model, cfg, names, checkpoint.get('orientation', 'exif')


def draw_image(model, source, output, source_name, names, torch, pil_to_tensor,
               score_threshold=0.65, nms_threshold=0.5, batch_size=4, tile_filter=None):
    from PIL import Image, ImageDraw, ImageFont, ImageOps
    from torchvision.ops import nms

    Image.MAX_IMAGE_PIXELS = 120_000_000
    with Image.open(source) as src:
        image = (ImageOps.exif_transpose(src) if output['orientation'] == 'exif' else src).convert('RGB')
    width, height = image.size
    candidates = []
    model.eval()
    with torch.no_grad():
        tile_items = [(x, y) for y in tile_starts(height, output['tile_size'], output['overlap'])
                      for x in tile_starts(width, output['tile_size'], output['overlap'])]
        if tile_filter is not None:
            tile_items = [item for item in tile_items if item in tile_filter]
        for start in range(0, len(tile_items), batch_size):
            batch_items = tile_items[start:start + batch_size]
            tensors = []
            for x, y in batch_items:
                tile = Image.new('RGB', (output['tile_size'], output['tile_size']), (0, 0, 0))
                tile.paste(image.crop((x, y, min(width, x + output['tile_size']), min(height, y + output['tile_size']))), (0, 0))
                tensors.append(pil_to_tensor(tile).float() / 255.0)
            predictions = model(tensors)
            for (x, y), pred in zip(batch_items, predictions):
                for index, score in enumerate(pred['scores'].tolist()):
                    if score < score_threshold:
                        continue
                    label = int(pred['labels'][index])
                    box = pred['boxes'][index].tolist()
                    mask = pred['masks'][index, 0].cpu() >= 0.5
                    candidates.append({'score': float(score), 'label': label,
                        'box': [box[0] + x, box[1] + y, box[2] + x, box[3] + y],
                        'mask': mask, 'tile_x': x, 'tile_y': y})
    kept = []
    for label in sorted(names):
        indexes = [i for i, item in enumerate(candidates) if item['label'] == label]
        if not indexes:
            continue
        boxes = torch.tensor([candidates[i]['box'] for i in indexes], dtype=torch.float32)
        scores = torch.tensor([candidates[i]['score'] for i in indexes], dtype=torch.float32)
        kept.extend(indexes[i] for i in nms(boxes, scores, nms_threshold).tolist())
    kept.sort(key=lambda i: candidates[i]['score'], reverse=True)

    colors = [(255, 70, 50), (50, 220, 90), (50, 130, 255), (255, 190, 30), (210, 70, 220)]
    canvas = image.copy()
    records = []
    for index in kept:
        item = candidates[index]
        x, y = item['tile_x'], item['tile_y']
        right, bottom = min(width, x + output['tile_size']), min(height, y + output['tile_size'])
        patch_mask = item['mask'][:bottom-y, :right-x].to(torch.uint8).mul(255).numpy()
        mask = Image.fromarray(patch_mask, mode='L')
        color = colors[(item['label'] - 1) % len(colors)]
        patch = canvas.crop((x, y, right, bottom))
        tint = Image.new('RGB', patch.size, color)
        patch.paste(Image.blend(patch, tint, 0.38), (0, 0), mask)
        canvas.paste(patch, (x, y))
        records.append({'image': source_name, 'class': names[item['label']], 'score': item['score'],
                        'box_xyxy': [round(v, 1) for v in item['box']]})

    scale = min(1.0, 3000 / max(width, height))
    preview = canvas.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(preview)
    font = ImageFont.load_default()
    for index in kept:
        item = candidates[index]
        x1, y1, x2, y2 = [round(v * scale) for v in item['box']]
        color = colors[(item['label'] - 1) % len(colors)]
        label = f"{names[item['label']]} {item['score']:.2f}"
        # The colored region is the predicted mask; use the box only to place text.
        draw.text((x1, max(0, y1 - 14)), label, fill='white', stroke_width=2, stroke_fill='black', font=font)
    target = output['directory'] / f'{Path(source_name).stem}_predictions.jpg'
    preview.save(target, quality=90)
    image.close()
    canvas.close()
    preview.close()
    return records


def main():
    parser = argparse.ArgumentParser(description='Visualize predictions from a trained Mask R-CNN on holdout images')
    parser.add_argument('--model', required=True, help='GCS or local model.pt from a training run')
    parser.add_argument('--coco', required=True, help='COCO JSON used by that training run')
    parser.add_argument('--images', required=True, help='Image root used by that training run')
    parser.add_argument('--split-manifest', required=True, help='split_manifest.json from that training run')
    parser.add_argument('--out', required=True, help='New GCS or local output folder')
    parser.add_argument('--score-threshold', type=float, default=0.65)
    parser.add_argument('--nms-iou', type=float, default=0.5)
    parser.add_argument('--max-images', type=int, help='Optional cap for a quick preview')
    parser.add_argument('--batch-size', type=int, default=4,
                        help='Number of 640x640 tiles inferred together; lower to 1 if memory is insufficient')
    parser.add_argument('--overlap', type=int, default=128,
                        help='Tile overlap in pixels; 64 is faster, 128 matches training configuration')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if not 0 <= args.overlap < 640:
        parser.error('--overlap must be between 0 and 639')
    import torch
    import torchvision
    from PIL import Image
    from torchvision.transforms.functional import pil_to_tensor

    Image.MAX_IMAGE_PIXELS = 120_000_000
    coco = json.loads(path(args.coco).read_text(encoding='utf-8-sig'))
    image_rows = {row['id']: row['file_name'] for row in coco['images']}
    split = json.loads(path(args.split_manifest).read_text(encoding='utf-8'))
    positive = [(row['file_name'], row['image_id']) for row in split['positive_validation']]
    negative = [(row['file_name'], row.get('image_id')) for row in split['verified_negative_validation']]
    if args.max_images and len(positive) + len(negative) > args.max_images:
        negative_slots = min(len(negative), max(1, args.max_images // 10))
        positive_slots = max(0, args.max_images - negative_slots)
        if positive_slots and len(positive) > positive_slots:
            if positive_slots == 1:
                indexes = [len(positive) // 2]
            else:
                indexes = [round(i * (len(positive) - 1) / (positive_slots - 1))
                           for i in range(positive_slots)]
            positive = [positive[index] for index in indexes]
        else:
            positive = positive[:positive_slots]
        negative = negative[:negative_slots]
    selected = positive + negative
    directory = path(args.out)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError(f'Use a new empty --out folder: {directory}')
    model, cfg, names, orientation = load_model(path(args.model), torch)
    output_cfg = {'directory': directory, 'tile_size': cfg['crop_size'],
                  'overlap': args.overlap, 'orientation': orientation}
    all_records = []
    timing = []
    for number, (relative_name, image_id) in enumerate(selected, 1):
        rel = PurePosixPath(str(relative_name).replace('\\', '/'))
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError(f'Invalid relative image path in split manifest: {relative_name}')
        source = path(args.images).joinpath(*rel.parts)
        print(f'PREDICT_IMAGE {number}/{len(selected)} image_id={image_id} file={relative_name}', flush=True)
        started = time.perf_counter()
        image_records = draw_image(model, source, output_cfg, str(relative_name), names,
                                   torch, pil_to_tensor, args.score_threshold, args.nms_iou,
                                   args.batch_size)
        all_records.extend(image_records)
        seconds = time.perf_counter() - started
        timing.append({'image_id': image_id, 'file_name': str(relative_name),
                       'seconds': seconds, 'detections': len(image_records)})
        print(f'PREDICT_IMAGE_DONE {number}/{len(selected)} file={relative_name} '
              f'seconds={seconds:.2f} detections={timing[-1]["detections"]}', flush=True)
    (directory / 'predictions.json').write_text(json.dumps(all_records, indent=2), encoding='utf-8')
    (directory / 'prediction_timing.json').write_text(
        json.dumps({'images': timing, 'total_seconds': sum(row['seconds'] for row in timing),
                    'average_seconds_per_image': sum(row['seconds'] for row in timing) / len(timing)},
                   indent=2), encoding='utf-8')
    print(f'PREDICTIONS_SAVED images={len(selected)} detections={len(all_records)} out={args.out}', flush=True)


if __name__ == '__main__':
    main()
