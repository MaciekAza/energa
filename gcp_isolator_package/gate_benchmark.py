"""Compare lightweight tile gates before running the full Mask R-CNN.

The gate only decides whether a native 640x640 tile is worth sending to the
segmentation model. It never changes the tile size used for final masks.
"""
import argparse
import json
import random
import time
from pathlib import Path, PurePosixPath

from train import path, prepare_grid_tiles, prepare_negative_tiles, read_coco, tile_starts
from predict_validation import draw_image, load_model


def make_gate(name, torch, torchvision):
    from torchvision.models import (
        EfficientNet_B0_Weights, MobileNet_V3_Small_Weights, ResNet18_Weights,
        efficientnet_b0, mobilenet_v3_small, resnet18,
    )
    from torchvision.transforms import Compose, Normalize, Resize, ToTensor
    gate_transform = Compose([
        Resize((224, 224), antialias=True),
        ToTensor(),
        Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    if name == 'mobilenet_v3_small':
        weights = MobileNet_V3_Small_Weights.DEFAULT
        model = mobilenet_v3_small(weights=weights)
        for parameter in model.parameters():
            parameter.requires_grad = False
        model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, 2)
        return model, gate_transform
    if name == 'resnet18':
        weights = ResNet18_Weights.DEFAULT
        model = resnet18(weights=weights)
        for parameter in model.parameters():
            parameter.requires_grad = False
        model.fc = torch.nn.Linear(model.fc.in_features, 2)
        return model, gate_transform
    if name == 'efficientnet_b0':
        weights = EfficientNet_B0_Weights.DEFAULT
        model = efficientnet_b0(weights=weights)
        for parameter in model.parameters():
            parameter.requires_grad = False
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 2)
        return model, gate_transform
    raise ValueError(f'Unknown gate model: {name}')


class GateDataset:
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from PIL import Image
        filename, label = self.rows[index]
        with Image.open(filename) as image:
            tensor = self.transform(image.convert('RGB'))
        return tensor, label


def train_gate(model, transform, rows, epochs, batch_size, torch):
    dataset = GateDataset(rows, transform)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.001)
    model.train()
    order = list(range(len(dataset)))
    history = []
    for epoch in range(1, epochs + 1):
        random.Random(42 + epoch).shuffle(order)
        total_loss = 0.0
        correct = 0
        for start in range(0, len(order), batch_size):
            indexes = order[start:start + batch_size]
            batch, labels = zip(*(dataset[index] for index in indexes))
            x = torch.stack(batch)
            y = torch.tensor(labels, dtype=torch.int64)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(indexes)
            correct += int((logits.argmax(1) == y).sum())
        history.append({'epoch': epoch, 'loss': total_loss / len(dataset),
                        'accuracy': correct / len(dataset)})
    return history


def gate_scores(model, transform, image, coordinates, batch_size, torch):
    from PIL import Image
    model.eval()
    scores = {}
    with torch.no_grad():
        for start in range(0, len(coordinates), batch_size):
            batch_coords = coordinates[start:start + batch_size]
            tensors = []
            for x, y in batch_coords:
                tile = Image.new('RGB', (640, 640), (0, 0, 0))
                tile.paste(image.crop((x, y, min(image.width, x + 640), min(image.height, y + 640))), (0, 0))
                tensors.append(transform(tile))
            probabilities = torch.softmax(model(torch.stack(tensors)), dim=1)[:, 1].tolist()
            scores.update({coordinate: float(score) for coordinate, score in zip(batch_coords, probabilities)})
    return scores


def add_neighbours(selected, coordinates, overlap):
    if not selected:
        return set()
    stride = 640 - overlap
    return {coordinate for coordinate in coordinates
            if any(abs(coordinate[0] - x) <= stride and abs(coordinate[1] - y) <= stride
                   for x, y in selected)}


def main():
    parser = argparse.ArgumentParser(description='Benchmark learned tile gates with the existing Mask R-CNN')
    parser.add_argument('--model', required=True, help='Existing Mask R-CNN model.pt')
    parser.add_argument('--coco', required=True)
    parser.add_argument('--images', required=True)
    parser.add_argument('--split-manifest', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--models', default='mobilenet_v3_small,resnet18,efficientnet_b0')
    parser.add_argument('--max-images', type=int, default=10)
    parser.add_argument('--gate-epochs', type=int, default=1)
    parser.add_argument('--gate-batch-size', type=int, default=32)
    parser.add_argument('--mask-batch-size', type=int, default=4)
    parser.add_argument('--overlap', type=int, default=128)
    parser.add_argument('--gate-threshold', type=float, default=0.15)
    parser.add_argument('--score-threshold', type=float, default=0.65)
    args = parser.parse_args()
    if args.max_images < 1 or args.gate_epochs < 1 or args.gate_batch_size < 1 or args.mask_batch_size < 1:
        parser.error('max-images, gate-epochs and batch sizes must be positive')
    if not 0 <= args.overlap < 640 or not 0.0 < args.gate_threshold < 1.0:
        parser.error('overlap must be 0..639 and gate-threshold must be between 0 and 1')

    import torch
    import torchvision
    from PIL import Image, ImageOps
    from torchvision.transforms.functional import pil_to_tensor

    output = path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f'Use a new empty --out folder: {output}')
    images, rels, cats, anns, counts = read_coco(path(args.coco))
    category_labels = {cid: label for cid, (label, _) in cats.items()}
    category_names = {cid: name for cid, (_, name) in cats.items()}
    split = json.loads(path(args.split_manifest).read_text(encoding='utf-8'))
    positive_preview = [(row['file_name'], row['image_id']) for row in split['positive_validation']]
    negative_preview = [(row['file_name'], row.get('image_id'))
                        for row in split['verified_negative_validation']]
    negative_count = min(len(negative_preview), max(1, args.max_images // 5))
    positive_count = min(len(positive_preview), args.max_images - negative_count)
    preview = positive_preview[:positive_count] + negative_preview[:negative_count]
    if len(preview) < args.max_images:
        preview.extend(positive_preview[positive_count:args.max_images - len(preview) + positive_count])
    if not preview:
        raise ValueError('split-manifest has no validation images')

    train_rows = []
    with __import__('tempfile').TemporaryDirectory(prefix='gate_benchmark_') as temporary:
        temporary = Path(temporary)
        positive_dir = temporary / 'positive'
        negative_dir = temporary / 'negative'
        positive_dir.mkdir()
        negative_dir.mkdir()
        max_tiles = 2000
        for row in split['positive_train']:
            if len(train_rows) >= max_tiles:
                break
            image_id = row['image_id']
            filename = path(args.images).joinpath(*PurePosixPath(rels[image_id]).parts)
            generated = prepare_grid_tiles(filename, image_id, rels[image_id], anns[image_id], images[image_id],
                                           category_labels, category_names, positive_dir,
                                           tile_size=640, orientation='exif')
            train_rows.extend((sample['image_path'], 1) for sample in generated[:max_tiles - len(train_rows)])
        negative_rows = []
        for row in split.get('verified_negative_train', []):
            if len(negative_rows) >= max_tiles:
                break
            relative = PurePosixPath(str(row['file_name']).replace('\\', '/'))
            filename = path(args.images).joinpath(*relative.parts)
            generated = prepare_negative_tiles(filename, row.get('image_id') or row['file_name'], relative,
                                               negative_dir, tile_size=640, orientation='exif')
            negative_rows.extend(sample['image_path'] for sample in generated[:max_tiles - len(negative_rows)])
        if not train_rows or not negative_rows:
            raise ValueError('The split manifest needs positive training tiles and verified negative training images')
        negative_rows = negative_rows[:len(train_rows)]
        train_rows.extend((filename, 0) for filename in negative_rows)
        random.Random(42).shuffle(train_rows)

        mask_model, mask_cfg, names, orientation = load_model(path(args.model), torch)
        summary = {'settings': vars(args), 'models': {}}
        timing_rows = []
        for model_name in [value.strip() for value in args.models.split(',') if value.strip()]:
            print(f'GATE_TRAIN_STARTED model={model_name} samples={len(train_rows)}', flush=True)
            gate, transform = make_gate(model_name, torch, torchvision)
            history = train_gate(gate, transform, train_rows, args.gate_epochs, args.gate_batch_size, torch)
            model_dir = output / model_name
            model_dir.mkdir()
            torch.save({'model_state_dict': gate.state_dict(), 'model': model_name,
                        'gate_threshold': args.gate_threshold}, model_dir / 'gate_model.pt')
            (model_dir / 'gate_training.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
            gate_summary = {'training': history, 'images': {}}
            for number, (relative_name, image_id) in enumerate(preview, 1):
                relative = PurePosixPath(str(relative_name).replace('\\', '/'))
                source = path(args.images).joinpath(*relative.parts)
                with Image.open(source) as source_file:
                    image = (ImageOps.exif_transpose(source_file) if orientation == 'exif' else source_file).convert('RGB')
                coordinates = [(x, y) for y in tile_starts(image.height, 640, args.overlap)
                               for x in tile_starts(image.width, 640, args.overlap)]
                started = time.perf_counter()
                scores = gate_scores(gate, transform, image, coordinates, args.gate_batch_size, torch)
                selected = {coordinate for coordinate, score in scores.items() if score >= args.gate_threshold}
                selected = add_neighbours(selected, coordinates, args.overlap)
                mask_dir = model_dir / 'previews'
                mask_dir.mkdir(exist_ok=True)
                records = draw_image(mask_model, source,
                                     {'directory': mask_dir, 'tile_size': 640, 'overlap': args.overlap,
                                      'orientation': orientation},
                                     str(relative_name), names, torch,
                                     pil_to_tensor,
                                     args.score_threshold, 0.5, args.mask_batch_size, selected)
                elapsed = time.perf_counter() - started
                (mask_dir / f'{Path(relative_name).stem}_gate_scores.json').write_text(
                    json.dumps({'image': str(relative_name), 'scores': [
                        {'x': x, 'y': y, 'probability': score} for (x, y), score in scores.items()],
                        'selected_tiles': len(selected), 'total_tiles': len(coordinates),
                        'mask_detections': len(records), 'seconds': elapsed}, indent=2), encoding='utf-8')
                gate_summary['images'][str(relative_name)] = {
                    'selected_tiles': len(selected), 'total_tiles': len(coordinates),
                    'candidate_fraction': len(selected) / len(coordinates),
                    'mask_detections': len(records), 'seconds_gate_and_masks': elapsed}
                timing_rows.append({'model': model_name, 'image': str(relative_name),
                                    'seconds_gate_and_masks': elapsed,
                                    'candidate_tiles': len(selected),
                                    'total_tiles': len(coordinates)})
                image.close()
                print(f'GATE_IMAGE model={model_name} image={number}/{len(preview)} '
                      f'candidates={len(selected)}/{len(coordinates)} seconds={elapsed:.1f}', flush=True)
            summary['models'][model_name] = gate_summary
        (output / 'benchmark_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        (output / 'prediction_timing.json').write_text(json.dumps(timing_rows, indent=2), encoding='utf-8')
    print(f'GATE_BENCHMARK_SAVED out={args.out}', flush=True)


if __name__ == '__main__':
    main()
