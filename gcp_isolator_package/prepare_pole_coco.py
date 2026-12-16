#!/usr/bin/env python3
"""Merge nested LabelMe GORA_SLUPA rectangle annotations into one COCO dataset.

Output layout:
    OUTPUT/
      images/                       # original image files, copied unchanged
      annotations/instances.json    # COCO object detection annotations
      conversion_report.json

Only images with at least one GORA_SLUPA rectangle are included by default.
Empty LabelMe files are included only when --include-empty-as-negative is set,
and then must be confirmed negatives. Other label-only images are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
TARGET_LABEL = "GORA_SLUPA"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_image(json_path: Path, image_path_value: Any, source_root: Path) -> Path | None:
    candidates: list[Path] = []
    if isinstance(image_path_value, str) and image_path_value.strip():
        raw = Path(image_path_value.strip())
        if raw.is_absolute():
            candidates.append(raw)
        else:
            candidates.append(json_path.parent / raw)
        # LabelMe files can retain an old path after folders were moved.
        candidates.append(json_path.parent / raw.name)

    # Most LabelMe exports place the image beside its JSON and share the stem.
    candidates.extend(
        p for p in json_path.parent.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and p.stem == json_path.stem
    )

    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate).casefold()
        if key not in seen and candidate.is_file() and candidate.suffix.lower() in IMAGE_EXTENSIONS:
            return candidate.resolve()
        seen.add(key)

    # Last resort: search by basename, but accept only an unambiguous match.
    basename = Path(str(image_path_value)).name if image_path_value else json_path.stem
    if basename:
        matches = [
            p.resolve() for p in source_root.rglob(basename)
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if len(matches) == 1:
            return matches[0]
    return None


def rectangle_bbox(shape: dict[str, Any], width: int, height: int) -> list[float]:
    if shape.get("shape_type", "rectangle") != "rectangle":
        raise ValueError(f"shape_type={shape.get('shape_type')!r}; expected 'rectangle'")
    points = shape.get("points")
    if not isinstance(points, list) or len(points) < 2:
        raise ValueError("rectangle must contain at least two points")
    try:
        xs = [float(point[0]) for point in points]
        ys = [float(point[1]) for point in points]
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError("rectangle has invalid points") from exc

    x1 = max(0.0, min(float(width), min(xs)))
    y1 = max(0.0, min(float(height), min(ys)))
    x2 = max(0.0, min(float(width), max(xs)))
    y2 = max(0.0, min(float(height), max(ys)))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("rectangle has zero or negative area after clipping to the image")
    return [x1, y1, x2 - x1, y2 - y1]


def parse_labelme(
    json_path: Path, source_root: Path, include_empty_as_negative: bool
) -> dict[str, Any] | None:
    try:
        data = json.loads(json_path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        raise ValueError(f"cannot read JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("LabelMe JSON root is not an object")

    shapes = data.get("shapes", [])
    if not isinstance(shapes, list):
        raise ValueError("'shapes' is not a list")
    target_shapes = [s for s in shapes if isinstance(s, dict) and s.get("label") == TARGET_LABEL]
    # An empty LabelMe file is not assumed to be a verified negative.
    if not shapes and not include_empty_as_negative:
        return None
    if shapes and not target_shapes:
        return None

    image_path = resolve_image(json_path, data.get("imagePath"), source_root)
    if image_path is None:
        raise ValueError(f"matching image not found (imagePath={data.get('imagePath')!r})")

    try:
        width, height = int(data["imageWidth"]), int(data["imageHeight"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("missing/invalid imageWidth or imageHeight") from exc
    if width <= 0 or height <= 0:
        raise ValueError("imageWidth and imageHeight must be positive")

    boxes = []
    for index, shape in enumerate(target_shapes):
        try:
            boxes.append(rectangle_bbox(shape, width, height))
        except ValueError as exc:
            raise ValueError(f"shape {index} ({TARGET_LABEL}): {exc}") from exc

    return {
        "json_path": json_path,
        "image_path": image_path,
        "width": width,
        "height": height,
        "boxes": boxes,
        "digest": sha256_file(image_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Combine nested LabelMe GORA_SLUPA rectangle annotations into COCO."
    )
    parser.add_argument("--input", required=True, help="Root folder containing nested images and LabelMe JSON files")
    parser.add_argument("--output", required=True, help="New output folder; it must not already contain files")
    parser.add_argument(
        "--include-empty-as-negative",
        action="store_true",
        help="Include empty LabelMe files as negative images; use only if each was manually verified to contain no target",
    )
    args = parser.parse_args()

    source_root = Path(args.input).expanduser().resolve()
    output_root = Path(args.output).expanduser().resolve()
    if not source_root.is_dir():
        parser.error(f"input folder does not exist: {source_root}")
    if output_root == source_root or source_root in output_root.parents:
        parser.error("output must be outside the input folder")
    if output_root.exists() and any(output_root.iterdir()):
        parser.error(f"output folder is not empty: {output_root}")

    json_files = sorted(source_root.rglob("*.json"))
    if not json_files:
        parser.error(f"no .json files found under: {source_root}")

    records_by_digest: dict[str, dict[str, Any]] = {}
    skipped_without_targets = 0
    errors: list[str] = []
    for json_path in json_files:
        try:
            record = parse_labelme(json_path, source_root, args.include_empty_as_negative)
            if record is None:
                skipped_without_targets += 1
                continue
            previous = records_by_digest.get(record["digest"])
            if previous is None:
                records_by_digest[record["digest"]] = record
            else:
                if (previous["width"], previous["height"]) != (record["width"], record["height"]):
                    raise ValueError("duplicate image content has inconsistent LabelMe dimensions")
                previous["boxes"].extend(record["boxes"])
        except Exception as exc:
            errors.append(f"{json_path}: {exc}")

    if errors:
        print("Dataset not created because some annotation files need fixing:", file=sys.stderr)
        for error in errors[:50]:
            print(f" - {error}", file=sys.stderr)
        if len(errors) > 50:
            print(f" - ... and {len(errors) - 50} more", file=sys.stderr)
        return 2
    if not records_by_digest:
        parser.error("no usable GORA_SLUPA annotations found (empty JSONs are excluded by default)")

    images_dir = output_root / "images"
    annotations_dir = output_root / "annotations"
    images_dir.mkdir(parents=True, exist_ok=True)
    annotations_dir.mkdir(parents=True, exist_ok=True)

    coco_images = []
    coco_annotations = []
    label_counts: Counter[str] = Counter()
    image_records = sorted(records_by_digest.values(), key=lambda item: item["digest"])
    for image_id, record in enumerate(image_records, start=1):
        source_image: Path = record["image_path"]
        file_name = f"{source_image.stem[:100]}_{record['digest'][:12]}{source_image.suffix.lower()}"
        shutil.copy2(source_image, images_dir / file_name)
        coco_images.append({
            "id": image_id,
            "file_name": f"images/{file_name}",
            "width": record["width"],
            "height": record["height"],
        })

        # Avoid duplicate boxes when the same JSON/image tree was copied twice.
        seen_boxes: set[tuple[float, float, float, float]] = set()
        for box in record["boxes"]:
            key = tuple(round(value, 3) for value in box)
            if key in seen_boxes:
                continue
            seen_boxes.add(key)
            x, y, box_width, box_height = box
            coco_annotations.append({
                "id": len(coco_annotations) + 1,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [round(x, 3), round(y, 3), round(box_width, 3), round(box_height, 3)],
                "area": round(box_width * box_height, 3),
                "iscrowd": 0,
            })
        label_counts["positive" if seen_boxes else "empty_negative"] += 1

    coco = {
        "info": {"description": "GORA_SLUPA pole-head detection dataset converted from LabelMe"},
        "licenses": [],
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": [{"id": 1, "name": TARGET_LABEL, "supercategory": "support_structure"}],
    }
    coco_path = annotations_dir / "instances.json"
    coco_path.write_text(json.dumps(coco, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report = {
        "source_root": str(source_root),
        "labelme_json_files_found": len(json_files),
        "unique_images_included": len(coco_images),
        "bounding_boxes": len(coco_annotations),
        "positive_images": label_counts["positive"],
        "empty_negative_images": label_counts["empty_negative"],
        "jsons_skipped_without_target": skipped_without_targets,
        "duplicate_images_merged_by_sha256": len(json_files) - skipped_without_targets - len(records_by_digest),
        "coco_file": "annotations/instances.json",
    }
    (output_root / "conversion_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nDataset ready: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
