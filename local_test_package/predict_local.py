"""Draw RF-DETR-Seg predictions on the local COCO tiles prepared by train_local.py."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Rysuj maski RF-DETR-Seg na lokalnych kafelkach")
    parser.add_argument("--weights", required=True, help="checkpoint_best_total.pth")
    parser.add_argument("--tiles", required=True, help="Katalog z plikami JPG kafelków")
    parser.add_argument("--classes", required=True, help="classes.json utworzony przez trening")
    parser.add_argument("--out", required=True, help="Katalog na podglądy JPG")
    parser.add_argument("--resolution", type=int, default=384)
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args()

    import cv2
    import numpy as np
    from rfdetr import RFDETRSegNano

    classes = json.loads(Path(args.classes).read_text(encoding="utf-8"))
    class_names = [classes[k] for k in sorted(classes, key=lambda x: int(x))]
    model = RFDETRSegNano(pretrain_weights=args.weights, num_classes=len(class_names),
                          resolution=args.resolution, device="cpu")
    tiles = sorted(Path(args.tiles).glob("*.jpg"))[:args.limit]
    if not tiles:
        raise FileNotFoundError(f"Nie znaleziono kafelków JPG: {args.tiles}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for tile in tiles:
        image_bgr = cv2.imread(str(tile))
        if image_bgr is None:
            print(f"SKIP unreadable={tile}", flush=True)
            continue
        detections = model.predict(str(tile), threshold=args.threshold)
        masks = detections.mask
        if masks is not None:
            for index, mask in enumerate(masks):
                binary = np.asarray(mask, dtype=np.uint8)
                contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                color = (0, 220, 0)
                cv2.polylines(image_bgr, contours, True, color, 2)
                x1, y1, x2, y2 = detections.xyxy[index].astype(int).tolist()
                cls = int(detections.class_id[index])
                name = class_names[cls] if 0 <= cls < len(class_names) else f"class_{cls}"
                score = float(detections.confidence[index])
                cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, 1)
                cv2.putText(image_bgr, f"{name} {score:.2f}", (x1, max(16, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        target = out / tile.name
        cv2.imwrite(str(target), image_bgr)
        print(f"PREDICTED {target} detections={len(detections)}", flush=True)


if __name__ == "__main__":
    main()
