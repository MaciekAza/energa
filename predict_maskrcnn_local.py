"""Run the project's trained Mask R-CNN on every image in a local folder."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision.models.detection import maskrcnn_resnet50_fpn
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


def prepare_image(filename, orientation):
    # Match the training pipeline's bounded 640 px input, including JPEG draft
    # decoding so large aerial photos do not need to be held at full resolution.
    with Image.open(filename) as src:
        if src.format == "JPEG":
            src.draft("RGB", (640, 640))
        image = ImageOps.exif_transpose(src) if orientation == "exif" else src.copy()
        image = image.convert("RGB")
    image.thumbnail((640, 640), Image.Resampling.BILINEAR)
    return image


def tint_mask(image, mask, color):
    mask_image = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    color_layer = Image.new("RGBA", image.size, (*color, 92))
    transparent = Image.new("RGBA", image.size, (0, 0, 0, 0))
    return Image.composite(color_layer, transparent, mask_image)


def render_predictions(image, prediction, labels_by_id, score_threshold, mask_threshold):
    result = image.convert("RGBA")
    draw = ImageDraw.Draw(result)
    scores = prediction["scores"].detach().cpu().tolist()
    labels = prediction["labels"].detach().cpu().tolist()
    boxes = prediction["boxes"].detach().cpu().tolist()
    masks = prediction["masks"].detach().cpu().numpy()

    kept = [i for i, score in enumerate(scores) if score >= score_threshold]
    # Paint low-confidence instances first so stronger detections remain visible.
    kept.sort(key=lambda i: scores[i])
    for i in kept:
        color = PALETTE[(labels[i] - 1) % len(PALETTE)]
        mask = masks[i, 0] >= mask_threshold
        if mask.shape != (image.height, image.width):
            mask = np.asarray(
                Image.fromarray(mask.astype(np.uint8) * 255).resize(
                    image.size, Image.Resampling.NEAREST
                )
            ) > 0
        result.alpha_composite(tint_mask(image, mask, color))

        x1, y1, x2, y2 = boxes[i]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        label = labels_by_id.get(labels[i], f"class_{labels[i]}")
        draw.text((max(0, x1), max(0, y1 - 14)), f"{label} {scores[i]:.2f}", fill=color)

    return result.convert("RGB"), len(kept)


def main():
    parser = argparse.ArgumentParser(
        description="Overlay Mask R-CNN predictions on every image in a folder."
    )
    parser.add_argument("--weights", required=True, help="Path to downloaded model.pt")
    parser.add_argument("--images", required=True, help="Folder to scan recursively")
    parser.add_argument("--out", required=True, help="Folder for images with masks")
    parser.add_argument("--score-threshold", type=float, default=0.25)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=0, help="Optional maximum; 0 means all")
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
    print(f"MODEL_READY device={device} classes={labels_by_id}", flush=True)
    print(f"IMAGES_FOUND count={len(files)}", flush=True)

    succeeded = 0
    failed = 0
    for index, filename in enumerate(files, start=1):
        try:
            image = prepare_image(filename, orientation)
            tensor = pil_to_tensor(image).float().div_(255).to(device)
            with torch.inference_mode():
                prediction = model([tensor])[0]
            rendered, count = render_predictions(
                image, prediction, labels_by_id,
                args.score_threshold, args.mask_threshold,
            )
            destination = output / filename.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            rendered.save(destination)
            succeeded += 1
            print(f"[{index}/{len(files)}] OK detections={count} {filename}", flush=True)
        except Exception as exc:
            failed += 1
            print(f"[{index}/{len(files)}] ERROR {filename}: {type(exc).__name__}: {exc}", flush=True)

    print(f"DONE saved={succeeded} failed={failed} output={output}", flush=True)


if __name__ == "__main__":
    main()
