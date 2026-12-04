"""Local CPU pilot: COCO polygons -> overlapping crops -> RF-DETR instance masks."""
import argparse
import json
import random
from collections import defaultdict, deque
from pathlib import Path, PurePosixPath


def load_coco(filename):
    data = json.loads(Path(filename).read_text(encoding="utf-8-sig"))
    images = {row["id"]: row for row in data["images"]}
    if len(images) != len(data["images"]):
        raise ValueError("Powtórzone ID obrazów w COCO")
    categories = [c for c in sorted(data["categories"], key=lambda x: x["id"])
                  if c["name"].strip().lower() not in {"_background_", "background"}]
    if not categories:
        raise ValueError("COCO nie zawiera klas obiektów")
    cat_map = {c["id"]: i + 1 for i, c in enumerate(categories)}
    names = {i: c["name"] for i, c in enumerate(categories, 1)}
    anns = defaultdict(list)
    for ann in data["annotations"]:
        if ann["category_id"] not in cat_map:
            continue
        if ann.get("iscrowd", 0) or ann.get("ignore", 0):
            continue
        seg = ann.get("segmentation")
        if not isinstance(seg, list) or not seg:
            raise ValueError(f"Adnotacja {ann['id']}: oczekiwano poligonu COCO")
        for ring in seg:
            if not isinstance(ring, list) or len(ring) < 6 or len(ring) % 2:
                raise ValueError(f"Adnotacja {ann['id']}: niepoprawny poligon")
        anns[ann["image_id"]].append(ann)
    if not anns:
        raise ValueError("Brak adnotacji poligonowych")
    return data, images, categories, cat_map, names, anns


def image_path(root, filename):
    rel = PurePosixPath(filename.replace("\\", "/"))
    if not rel.parts or rel.is_absolute() or ".." in rel.parts or ":" in str(rel):
        raise ValueError(f"file_name musi być ścieżką względną: {filename}")
    return Path(root).joinpath(*rel.parts)


def choose_images(anns, limit, all_image_ids=(), background_limit=0):
    queues = defaultdict(deque)
    for image_id in sorted(anns):
        for category_id in sorted({a["category_id"] for a in anns[image_id]}):
            queues[category_id].append(image_id)
    ids, seen = [], set()
    while any(queues.values()) and len(ids) < limit:
        for queue in queues.values():
            while queue and queue[0] in seen:
                queue.popleft()
            if queue and len(ids) < limit:
                image_id = queue.popleft()
                ids.append(image_id)
                seen.add(image_id)
    backgrounds = sorted(set(all_image_ids) - set(anns))
    if background_limit and backgrounds:
        count = min(background_limit, len(backgrounds))
        indexes = [round(i * (len(backgrounds) - 1) / (count - 1))
                   for i in range(count)] if count > 1 else [len(backgrounds) // 2]
        ids.extend(backgrounds[i] for i in indexes)
    return ids


def tile_starts(length, tile, overlap):
    if length <= tile:
        return [0]
    stride = tile - overlap
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def polygon_for_tile(ann, x0, y0, width, height, min_area):
    from PIL import Image, ImageDraw
    import cv2
    import numpy as np

    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    for ring in ann["segmentation"]:
        points = [(round(ring[j] - x0), round(ring[j + 1] - y0))
                  for j in range(0, len(ring), 2)]
        draw.polygon(points, fill=1)
    arr = np.asarray(mask, dtype=np.uint8)
    if int(arr.sum()) < min_area:
        return None
    contours, _ = cv2.findContours(arr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        points = contour.reshape(-1, 2)
        if len(points) < 3:
            continue
        polygons.append(points.astype(float).reshape(-1).tolist())
    if not polygons:
        return None
    x, y, w, h = cv2.boundingRect(arr)
    return {"segmentation": polygons, "bbox": [float(x), float(y), float(w), float(h)],
            "area": float(arr.sum())}


def crop_dataset(data, images, categories, cat_map, names, anns, ids, image_root,
                 output_root, split, tile_size, overlap, max_tiles, min_area, orientation):
    from PIL import Image, ImageOps

    split_dir = Path(output_root) / split
    image_dir = split_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    output_images, output_anns = [], []
    next_image_id, next_ann_id = 1, 1
    selected_count = 0
    for source_id in ids:
        meta = images[source_id]
        src_path = image_path(image_root, meta["file_name"])
        if not src_path.is_file():
            raise FileNotFoundError(f"Brak zdjęcia COCO: {src_path}")
        with Image.open(src_path) as source:
            exif = source.getexif().get(274, 1)
            raw_size = source.size
            expected = (meta["width"], meta["height"])
            oriented_size = raw_size[::-1] if exif in (5, 6, 7, 8) and orientation == "exif" else raw_size
            if oriented_size != expected:
                raise ValueError(f"Size mismatch {src_path}: COCO={expected}, JPG={raw_size}, EXIF={exif}")
            image = ImageOps.exif_transpose(source).convert("RGB") if orientation == "exif" else source.convert("RGB")
        width, height = image.size
        windows = [(x, y) for y in tile_starts(height, tile_size, overlap)
                   for x in tile_starts(width, tile_size, overlap)]
        candidates = []
        empty_candidates = []
        for x0, y0 in windows:
            w, h = min(tile_size, width - x0), min(tile_size, height - y0)
            tile_annotations = []
            for ann in anns[source_id]:
                bx, by, bw, bh = ann["bbox"]
                if bx + bw <= x0 or by + bh <= y0 or bx >= x0 + w or by >= y0 + h:
                    continue
                mask_data = polygon_for_tile(ann, x0, y0, w, h, min_area)
                if mask_data is None:
                    continue
                tile_annotations.append({**mask_data, "category_id": cat_map[ann["category_id"]],
                                         "iscrowd": 0, "ignore": 0})
            if tile_annotations:
                candidates.append((x0, y0, w, h, tile_annotations))
            else:
                empty_candidates.append((x0, y0, w, h, []))
        if not candidates and not anns[source_id] and empty_candidates:
            candidates = [empty_candidates[len(empty_candidates) // 2]]
            empty_candidates = []
        if not candidates:
            raise ValueError(f"Nie znaleziono maski po przycięciu: image_id={source_id}")
        # Spread a small CPU pilot across the whole source image instead of taking only top-left tiles.
        if max_tiles and len(candidates) > max_tiles:
            indexes = [round(i * (len(candidates) - 1) / (max_tiles - 1))
                       for i in range(max_tiles)] if max_tiles > 1 else [len(candidates) // 2]
            candidates = [candidates[i] for i in indexes]
        if empty_candidates:
            candidates.append(empty_candidates[len(empty_candidates) // 2])
        for x0, y0, w, h, tile_annotations in candidates:
            tile_name = f"img{source_id}_x{x0}_y{y0}.jpg"
            image.crop((x0, y0, x0 + w, y0 + h)).save(image_dir / tile_name, quality=94)
            output_images.append({"id": next_image_id, "file_name": f"images/{tile_name}",
                                  "width": w, "height": h, "license": 0})
            for ann in tile_annotations:
                output_anns.append({"id": next_ann_id, "image_id": next_image_id,
                                    "category_id": ann["category_id"], "segmentation": ann["segmentation"],
                                    "bbox": ann["bbox"], "area": ann["area"], "iscrowd": 0})
                next_ann_id += 1
            next_image_id += 1
            selected_count += 1
        image.close()
        print(f"TILED image_id={source_id} tiles={len(candidates)}", flush=True)
    out_json = {"info": {"description": "local tiled COCO pilot"}, "licenses": [],
                "images": output_images,
                "categories": [{"id": i, "name": name, "supercategory": "none"}
                               for i, name in names.items()],
                "annotations": output_anns}
    (split_dir / "_annotations.coco.json").write_text(json.dumps(out_json), encoding="utf-8")
    return selected_count


def main():
    parser = argparse.ArgumentParser(description="Lokalny pilot segmentacji instancji na CPU")
    parser.add_argument("--coco", required=True, help="Lokalny plik COCO JSON")
    parser.add_argument("--images", required=True, help="Katalog wskazany przez images[].file_name")
    parser.add_argument("--out", default="runs/local_cpu_pilot", help="Katalog wynikowy")
    parser.add_argument("--limit", type=int, default=2, help="Maks. liczba oznaczonych zdjęć źródłowych")
    parser.add_argument("--background-images", type=int, default=0,
                        help="Dodatkowe zdjęcia bez poligonów jako przykłady tła")
    parser.add_argument("--max-tiles", type=int, default=16, help="Maks. dodatnich kafelków na zdjęcie; 0 = bez limitu")
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=128)
    parser.add_argument("--resolution", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--min-mask-area", type=int, default=8)
    parser.add_argument("--orientation", choices=("exif", "raw"), default="raw")
    parser.add_argument("--coco-only", action="store_true", help="Sprawdź sam COCO bez ML")
    parser.add_argument("--check-only", action="store_true", help="Przygotuj kafelki, bez treningu")
    args = parser.parse_args()
    if args.tile_size < 128 or not 0 <= args.overlap < args.tile_size:
        parser.error("Wymagane: tile-size >= 128 oraz 0 <= overlap < tile-size")
    if args.limit < 1 or args.epochs < 1 or args.threads < 1 or args.max_tiles < 0 or args.background_images < 0:
        parser.error("limit, epochs i threads muszą być dodatnie; max-tiles/background-images nieujemne")

    data, images, categories, cat_map, names, anns = load_coco(args.coco)
    ids = choose_images(anns, args.limit, images, args.background_images)
    if not ids:
        raise ValueError("Brak zdjęć z poligonami")
    print(f"COCO_OK images={len(images)} selected={len(ids)} classes={list(names.values())}", flush=True)
    if args.coco_only:
        return

    # A tiny local smoke test reuses the selected originals for validation. Do not treat those metrics as evaluation.
    random.Random(42).shuffle(ids)
    if len(ids) >= 5:
        n_valid = max(1, round(len(ids) * 0.2))
        valid_ids, train_ids = ids[:n_valid], ids[n_valid:]
    else:
        train_ids = valid_ids = ids
        print("PILOT_NOTE validation reuses training images; metrics are not independent", flush=True)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    dataset_dir = out / "dataset"
    for split in ("train", "valid"):
        split_ids = train_ids if split == "train" else valid_ids
        count = crop_dataset(data, images, categories, cat_map, names, anns, split_ids,
                             args.images, dataset_dir, split, args.tile_size, args.overlap,
                             args.max_tiles, args.min_mask_area, args.orientation)
        print(f"DATASET_OK split={split} tiles={count}", flush=True)
    if args.check_only:
        print(f"CHECK_DONE dataset={dataset_dir}", flush=True)
        return

    import torch
    from rfdetr import RFDETRSegNano
    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    model = RFDETRSegNano(num_classes=len(names), resolution=args.resolution, device="cpu")
    print("TRAINING_STARTED model=RFDETRSegNano device=cpu batch_size=1", flush=True)
    model.train(dataset_dir=str(dataset_dir), epochs=args.epochs, batch_size=1,
                lr=1e-4, output_dir=str(out / "model"), device="cpu",
                num_workers=0, class_names=list(names.values()))
    (out / "classes.json").write_text(json.dumps(names, indent=2), encoding="utf-8")
    print(f"TRAINING_FINISHED output={out / 'model'}", flush=True)


if __name__ == "__main__":
    main()
