"""Run the project's trained Mask R-CNN on every image in a local folder."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.ops import nms
from torchvision.transforms.functional import pil_to_tensor


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
PALETTE = [
    (40, 210, 80),
    (30, 170, 255),
    (255, 150, 30),
    (230, 60, 190),
    (255, 70, 70),
    (40, 220, 220),
]


def load_model(weights_path):
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    cfg = checkpoint["model_config"]
    model = maskrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        num_classes=cfg["num_classes"],
        min_size=cfg["min_size"],
        max_size=cfg["max_size"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def prepare_original(filename, orientation):
    with Image.open(filename) as src:
        original = ImageOps.exif_transpose(src) if orientation == "exif" else src.copy()
        return original.convert("RGB")


def tile_starts(length, tile_size, overlap):
    if length <= tile_size:
        return [0]
    stride = tile_size - overlap
    starts = list(range(0, length - tile_size + 1, stride))
    if starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


def collect_detections(prediction, score_threshold, scale_x=1.0, scale_y=1.0, offset_x=0, offset_y=0):
    scores = prediction["scores"].detach().cpu().tolist()
    labels = prediction["labels"].detach().cpu().tolist()
    boxes = prediction["boxes"].detach().cpu().tolist()
    masks = prediction["masks"].detach().cpu().numpy()
    height, width = masks.shape[-2:]
    detections = []

    for i, score in enumerate(scores):
        if score < score_threshold:
            continue
        x1, y1, x2, y2 = boxes[i]
        mx1 = max(0, min(width - 1, math.floor(x1)))
        my1 = max(0, min(height - 1, math.floor(y1)))
        mx2 = max(mx1 + 1, min(width, math.ceil(x2)))
        my2 = max(my1 + 1, min(height, math.ceil(y2)))

        out_x1 = max(0, math.floor(offset_x + x1 * scale_x))
        out_y1 = max(0, math.floor(offset_y + y1 * scale_y))
        out_x2 = max(out_x1 + 1, math.ceil(offset_x + x2 * scale_x))
        out_y2 = max(out_y1 + 1, math.ceil(offset_y + y2 * scale_y))
        target_size = (out_x2 - out_x1, out_y2 - out_y1)

        mask_crop = Image.fromarray(
            np.clip(masks[i, 0, my1:my2, mx1:mx2] * 255, 0, 255).astype(np.uint8),
            mode="L",
        )
        if mask_crop.size != target_size:
            mask_crop = mask_crop.resize(target_size, Image.Resampling.BILINEAR)
        detections.append({
            "score": float(score),
            "label": int(labels[i]),
            "box": (out_x1, out_y1, out_x2, out_y2),
            "mask": np.asarray(mask_crop),
        })
    return detections


def suppress_duplicates(detections, iou_threshold=0.5):
    kept = []
    for label in sorted({item["label"] for item in detections}):
        group = [item for item in detections if item["label"] == label]
        boxes = torch.tensor([item["box"] for item in group], dtype=torch.float32)
        scores = torch.tensor([item["score"] for item in group], dtype=torch.float32)
        kept.extend(group[i] for i in nms(boxes, scores, iou_threshold).tolist())
    return sorted(kept, key=lambda item: item["score"], reverse=True)


def infer_full_image(model, image, device, score_threshold):
    model_image = image.copy()
    model_image.thumbnail((640, 640), Image.Resampling.BILINEAR)
    tensor = pil_to_tensor(model_image).float().div_(255).to(device)
    with torch.inference_mode():
        prediction = model([tensor])[0]
    return collect_detections(
        prediction,
        score_threshold,
        scale_x=image.width / model_image.width,
        scale_y=image.height / model_image.height,
    )


def infer_tiles(model, image, device, score_threshold, tile_size, overlap):
    detections = []
    xs = tile_starts(image.width, tile_size, overlap)
    ys = tile_starts(image.height, tile_size, overlap)
    total = len(xs) * len(ys)
    tile_number = 0
    for y_index, y0 in enumerate(ys):
        core_top = 0 if y_index == 0 else (ys[y_index - 1] + tile_size + y0) / 2
        core_bottom = image.height if y_index == len(ys) - 1 else (y0 + tile_size + ys[y_index + 1]) / 2
        for x_index, x0 in enumerate(xs):
            tile_number += 1
            tile = image.crop((x0, y0, min(x0 + tile_size, image.width), min(y0 + tile_size, image.height)))
            tensor = pil_to_tensor(tile).float().div_(255).to(device)
            with torch.inference_mode():
                prediction = model([tensor])[0]
            found = collect_detections(
                prediction, score_threshold, offset_x=x0, offset_y=y0
            )
            core_left = 0 if x_index == 0 else (xs[x_index - 1] + tile_size + x0) / 2
            core_right = image.width if x_index == len(xs) - 1 else (x0 + tile_size + xs[x_index + 1]) / 2
            found = [
                item for item in found
                if core_left <= (item["box"][0] + item["box"][2]) / 2 < core_right
                and core_top <= (item["box"][1] + item["box"][3]) / 2 < core_bottom
            ]
            detections.extend(found)
            print(f"TILE {tile_number}/{total} detections={len(found)}", flush=True)
    return suppress_duplicates(detections)


def render_predictions(original, detections, labels_by_id, mask_threshold):
    result = original.convert("RGBA")
    draw = ImageDraw.Draw(result)
    line_width = max(2, min(original.size) // 1000)
    font_size = min(48, max(14, min(original.size) // 120))
    font_path = Path("C:/Windows/Fonts/arial.ttf")
    try:
        font = ImageFont.truetype(str(font_path), font_size) if font_path.is_file() else ImageFont.load_default()
    except OSError:
        font = ImageFont.load_default()

    # Paint weaker detections first so stronger masks remain visible.
    for item in sorted(detections, key=lambda row: row["score"]):
        label_id = item["label"]
        score = item["score"]
        out_x1, out_y1, out_x2, out_y2 = item["box"]
        patch_size = (out_x2 - out_x1, out_y2 - out_y1)
        color = PALETTE[(label_id - 1) % len(PALETTE)]

        mask_image = Image.fromarray(item["mask"], mode="L")
        mask_image = mask_image.point(lambda value: 255 if value >= mask_threshold * 255 else 0)
        # Add a bright, thick contour as well as a translucent fill so masks
        # remain visible over detailed aerial photos.
        inner = mask_image.filter(ImageFilter.MinFilter(3))
        edge = ImageChops.subtract(mask_image, inner).filter(ImageFilter.MaxFilter(3))
        color_layer = Image.new("RGBA", patch_size, (*color, 78))
        transparent = Image.new("RGBA", patch_size, (0, 0, 0, 0))
        result.alpha_composite(Image.composite(color_layer, transparent, mask_image), dest=(out_x1, out_y1))
        edge_layer = Image.new("RGBA", patch_size, (*color, 255))
        result.alpha_composite(Image.composite(edge_layer, transparent, edge), dest=(out_x1, out_y1))

        draw.rectangle((out_x1, out_y1, out_x2, out_y2), outline=color, width=line_width)
        label = labels_by_id.get(label_id, f"class_{label_id}")
        text = f"{label} {score:.2f}"
        text_box = draw.textbbox((0, 0), text, font=font)
        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]
        text_x = out_x1
        text_y = max(0, out_y1 - text_height - 6)
        draw.rectangle(
            (text_x, text_y, min(original.width, text_x + text_width + 8), text_y + text_height + 6),
            fill=(0, 0, 0, 180),
        )
        draw.text((text_x + 4, text_y + 2), text, font=font, fill=(*color, 255))

    return result.convert("RGB"), len(detections)


def main():
    parser = argparse.ArgumentParser(
        description="Overlay Mask R-CNN predictions on every image in a folder."
    )
    parser.add_argument("--weights", required=True, help="Path to downloaded model.pt")
    parser.add_argument("--images", required=True, help="Folder to scan recursively")
    parser.add_argument("--out", required=True, help="Folder for images with masks")
    parser.add_argument("--score-threshold", type=float, default=0.25)
    parser.add_argument("--mask-threshold", type=float, default=0.3)
    parser.add_argument("--limit", type=int, default=0, help="Optional maximum; 0 means all")
    parser.add_argument("--tile-size", type=int, default=None, help="Override model tile size; 0 disables tiling")
    parser.add_argument("--overlap", type=int, default=None, help="Override overlap between tiles")
    args = parser.parse_args()

    source = Path(args.images).expanduser().resolve()
    output = Path(args.out).expanduser().resolve()
    weights = Path(args.weights).expanduser().resolve()
    if not source.is_dir():
        parser.error(f"Images folder does not exist: {source}")
    if not weights.is_file():
        parser.error(f"Weights file does not exist: {weights}")
    if not 0 <= args.score_threshold <= 1 or not 0 <= args.mask_threshold <= 1:
        parser.error("Thresholds must be between 0 and 1")
    if args.limit < 0:
        parser.error("--limit must be zero or a positive number")

    files = [
        p for p in sorted(source.rglob("*"))
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and output not in p.parents
    ]
    if args.limit:
        files = files[:args.limit]
    if not files:
        parser.error(f"No supported images found in {source}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model(weights)
    model.to(device)
    orientation = checkpoint.get("orientation", "exif")
    labels_by_id = {int(k): str(v) for k, v in checkpoint["label_to_name"].items()}
    model_config = checkpoint.get("model_config", {})
    tile_size = args.tile_size if args.tile_size is not None else model_config.get("tile_size", 0)
    overlap = args.overlap if args.overlap is not None else model_config.get("overlap", 256)
    if tile_size < 0 or (tile_size and tile_size < 640):
        parser.error("--tile-size must be 0 or at least 640")
    if tile_size and not 0 <= overlap < tile_size:
        parser.error("--overlap must be >= 0 and smaller than --tile-size")
    print(f"MODEL_READY device={device} classes={labels_by_id} tile_size={tile_size} overlap={overlap}", flush=True)
    print(f"IMAGES_FOUND count={len(files)}", flush=True)

    succeeded = 0
    failed = 0
    for index, filename in enumerate(files, start=1):
        try:
            original = prepare_original(filename, orientation)
            if tile_size:
                detections = infer_tiles(
                    model, original, device, args.score_threshold,
                    tile_size, overlap,
                )
            else:
                detections = suppress_duplicates(
                    infer_full_image(model, original, device, args.score_threshold)
                )
            rendered, count = render_predictions(
                original, detections, labels_by_id, args.mask_threshold
            )
            destination = output / filename.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.suffix.lower() in {".jpg", ".jpeg"}:
                rendered.save(destination, quality=95, subsampling=0, optimize=True)
            else:
                rendered.save(destination)
            succeeded += 1
            print(f"[{index}/{len(files)}] OK detections={count} {filename}", flush=True)
        except Exception as exc:
            failed += 1
            print(f"[{index}/{len(files)}] ERROR {filename}: {type(exc).__name__}: {exc}", flush=True)

    print(f"DONE saved={succeeded} failed={failed} output={output}", flush=True)


if __name__ == "__main__":
    main()
