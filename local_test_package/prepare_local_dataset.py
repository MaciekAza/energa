"""Collect nested X-AnyLabeling images/JSON files into one local COCO dataset."""
import argparse
import hashlib
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path, PurePosixPath

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def canonical(path):
    return Path(path).resolve()


def resolve_image(reference, json_path, root, by_name):
    if reference:
        ref = Path(str(reference).replace("\\", "/"))
        candidates = [json_path.parent / ref, root / ref]
        for candidate in candidates:
            if candidate.is_file() and candidate.suffix.lower() in IMAGE_EXTS:
                return canonical(candidate)
        name = ref.name.lower()
        found = by_name.get(name, [])
        if len(found) == 1:
            return found[0]
        if len(found) > 1:
            siblings = [p for p in found if p.parent == json_path.parent]
            if len(siblings) == 1:
                return siblings[0]
            raise ValueError(f"Niejednoznaczne imagePath {reference} w {json_path}; pasujące pliki: {found[:5]}")
    # X-AnyLabeling sidecar JSON is often named after its adjacent image.
    matches = [p for p in by_name.get((json_path.stem + ext).lower(), [])
               if p.parent == json_path.parent]
    if len(matches) == 1:
        return matches[0]
    matches = [p for p in root.rglob(json_path.stem + ".*")
               if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if len(matches) == 1:
        return canonical(matches[0])
    return None


def normalize_polygon(segmentation, width, height):
    rings = []
    for ring in segmentation:
        if not isinstance(ring, list) or len(ring) < 6 or len(ring) % 2:
            continue
        points = []
        for x, y in zip(ring[::2], ring[1::2]):
            if type(x) not in (int, float) or type(y) not in (int, float):
                raise ValueError("Poligon zawiera współrzędne inne niż liczbowe")
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError("Poligon zawiera NaN/Inf")
            points.extend([min(max(float(x), 0.0), width - 1.0),
                           min(max(float(y), 0.0), height - 1.0)])
        if len(points) >= 6:
            rings.append(points)
    if not rings:
        return None
    all_x = [ring[i] for ring in rings for i in range(0, len(ring), 2)]
    all_y = [ring[i] for ring in rings for i in range(1, len(ring), 2)]
    x0, y0, x1, y1 = min(all_x), min(all_y), max(all_x), max(all_y)
    if x1 <= x0 or y1 <= y0:
        return None
    area = 0.0
    for ring in rings:
        pts = list(zip(ring[::2], ring[1::2]))
        area += abs(sum(pts[i][0] * pts[(i + 1) % len(pts)][1]
                        - pts[(i + 1) % len(pts)][0] * pts[i][1]
                        for i in range(len(pts)))) / 2.0
    if area <= 0:
        return None
    return {"segmentation": rings,
            "bbox": [x0, y0, x1 - x0, y1 - y0],
            "area": area}


def class_matches(name, wanted, exact):
    name = str(name).strip().casefold()
    wanted = wanted.strip().casefold()
    return name == wanted if exact else wanted in name


def main():
    parser = argparse.ArgumentParser(description="Konwersja zagnieżdżonych danych X-AnyLabeling do COCO")
    parser.add_argument("--source", required=True, help="Główny katalog ze wszystkimi zagnieżdżonymi folderami")
    parser.add_argument("--out", required=True, help="Nowy katalog wynikowy COCO")
    parser.add_argument("--class-name", default="LWP_8_20", help="Jedyna klasa izolatora do eksportu")
    parser.add_argument("--exact-label", action="store_true", help="Wymagaj dokładnej nazwy klasy; domyślnie dopasowanie fragmentu")
    args = parser.parse_args()
    root = Path(args.source).resolve()
    out = Path(args.out).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Brak katalogu źródłowego: {root}")
    if out == root or root in out.parents or out in root.parents:
        raise ValueError("Katalog --out musi być oddzielony od --source")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Katalog wynikowy nie jest pusty; wybierz nowy --out: {out}")

    image_paths = sorted(canonical(p) for p in root.rglob("*")
                         if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    by_name = defaultdict(list)
    for image in image_paths:
        by_name[image.name.lower()].append(image)
    if not image_paths:
        raise ValueError(f"Nie znaleziono zdjęć w {root}")

    # Index every image, including images with no matching annotation, as a COCO negative.
    records = {p: {"annotations": [], "width": None, "height": None} for p in image_paths}
    labels_seen, json_files = set(), sorted(root.rglob("*.json"))
    unmatched_json, skipped_shapes = [], 0
    polygon_signatures = defaultdict(set)

    def add_polygon(image, class_name, polygon):
        nonlocal skipped_shapes
        if not class_matches(class_name, args.class_name, args.exact_label):
            return
        records[image]["width"] = width
        records[image]["height"] = height
        normalized = normalize_polygon(polygon, width, height)
        if normalized is None:
            skipped_shapes += 1
            return
        signature = tuple(tuple(round(v, 3) for v in ring) for ring in normalized["segmentation"])
        if signature in polygon_signatures[image]:
            return
        polygon_signatures[image].add(signature)
        records[image]["annotations"].append(normalized)

    for json_path in json_files:
        try:
            data = json.loads(json_path.read_text(encoding="utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        if isinstance(data.get("images"), list) and isinstance(data.get("annotations"), list) and isinstance(data.get("categories"), list):
            cat_names = {c["id"]: c["name"] for c in data["categories"]}
            coco_images = {im["id"]: im for im in data["images"]}
            resolved = {}
            for image_id, meta in coco_images.items():
                image = resolve_image(meta.get("file_name"), json_path, root, by_name)
                if image is None:
                    unmatched_json.append(f"{json_path}: {meta.get('file_name')}")
                    continue
                resolved[image_id] = image
            for image_id, image in resolved.items():
                meta = coco_images[image_id]
                width, height = int(meta["width"]), int(meta["height"])
                from PIL import Image
                with Image.open(image) as im:
                    if im.size != (width, height):
                        raise ValueError(f"Wymiary COCO nie pasują do pliku {image}: COCO={(width, height)}, plik={im.size}")
                for ann in data["annotations"]:
                    if ann.get("image_id") != image_id or ann.get("iscrowd", 0) or ann.get("ignore", 0):
                        continue
                    label = cat_names.get(ann.get("category_id"), "")
                    labels_seen.add(str(label))
                    segmentation = ann.get("segmentation")
                    if isinstance(segmentation, list):
                        add_polygon(image, label, segmentation)
            continue

        if not isinstance(data.get("shapes"), list):
            continue
        image = resolve_image(data.get("imagePath"), json_path, root, by_name)
        if image is None:
            unmatched_json.append(str(json_path.relative_to(root)))
            continue
        from PIL import Image
        with Image.open(image) as im:
            width, height = im.size
        declared_w, declared_h = data.get("imageWidth"), data.get("imageHeight")
        if isinstance(declared_w, int) and declared_w > 0 and declared_w != width:
            raise ValueError(f"imageWidth nie pasuje: {json_path}={declared_w}, plik={width}")
        if isinstance(declared_h, int) and declared_h > 0 and declared_h != height:
            raise ValueError(f"imageHeight nie pasuje: {json_path}={declared_h}, plik={height}")
        for shape in data["shapes"]:
            label = str(shape.get("label", ""))
            labels_seen.add(label)
            if not class_matches(label, args.class_name, args.exact_label):
                continue
            shape_type = shape.get("shape_type", "polygon")
            points = shape.get("points", [])
            if shape_type not in {"polygon", "rectangle", "rotation", "quadrilateral"}:
                skipped_shapes += 1
                continue
            if not isinstance(points, list):
                skipped_shapes += 1
                continue
            if shape_type == "rectangle" and len(points) == 2:
                (x1, y1), (x2, y2) = points
                points = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            if len(points) < 3:
                skipped_shapes += 1
                continue
            flat = [coordinate for point in points for coordinate in point[:2]]
            add_polygon(image, label, [flat])

    if not any(record["annotations"] for record in records.values()):
        raise ValueError(f"Nie znaleziono poligonów klasy '{args.class_name}'. Klasy w plikach: {sorted(labels_seen)}")

    # Exact duplicate files in repeated folder copies are kept once. Conflicting annotations stop conversion.
    by_hash = {}
    selected = []
    selected_index = {}
    duplicates = 0
    for image in image_paths:
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        signature = tuple(sorted(polygon_signatures[image], key=repr))
        if digest in by_hash:
            prior_image, prior_signature = by_hash[digest]
            if signature != prior_signature:
                if not prior_signature and signature:
                    selected[selected_index[digest]] = image
                    by_hash[digest] = (image, signature)
                    duplicates += 1
                    continue
                if prior_signature and not signature:
                    duplicates += 1
                    continue
                raise ValueError(f"Powielone zdjęcie z różnymi adnotacjami: {prior_image} oraz {image}")
            duplicates += 1
            continue
        by_hash[digest] = (image, signature)
        selected_index[digest] = len(selected)
        selected.append(image)

    images_out, annotations_out = [], []
    image_dir = out / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    annotation_id = 1
    for image_id, image in enumerate(selected, 1):
        from PIL import Image
        with Image.open(image) as im:
            width, height = im.size
        filename = f"image_{image_id:06d}{image.suffix.lower()}"
        shutil.copy2(image, image_dir / filename)
        images_out.append({"id": image_id, "file_name": f"images/{filename}",
                           "width": width, "height": height})
        for ann in records[image]["annotations"]:
            annotations_out.append({"id": annotation_id, "image_id": image_id, "category_id": 1,
                                    **ann, "iscrowd": 0, "ignore": 0})
            annotation_id += 1

    out.mkdir(parents=True, exist_ok=True)
    coco = {"info": {"description": "Local X-AnyLabeling polygon dataset", "class_name": args.class_name},
            "licenses": [], "categories": [{"id": 1, "name": args.class_name, "supercategory": "none"}],
            "images": images_out, "annotations": annotations_out}
    (out / "annotations.json").write_text(json.dumps(coco, indent=2), encoding="utf-8")
    report = {"source": str(root), "target_class": args.class_name,
              "source_images": len(image_paths), "unique_images": len(selected),
              "exact_duplicate_images_skipped": duplicates,
              "images_with_target_polygons": sum(bool(records[p]["annotations"]) for p in selected),
              "target_instances": len(annotations_out), "labels_seen": sorted(labels_seen),
              "unsupported_or_empty_shapes_skipped": skipped_shapes,
              "unmatched_json_or_image_references": unmatched_json[:100]}
    (out / "conversion_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    print(f"COCO_READY {out / 'annotations.json'}", flush=True)


if __name__ == "__main__":
    main()
