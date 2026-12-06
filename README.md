# Mask R-CNN CPU: Cloud Build and Agent Platform

Upload `maskrcnn_cpu_pilot_pretrained.zip` to the code bucket, then submit the included `build-request.json` in Cloud Build. The build downloads and caches torchvision's COCO-pretrained Mask R-CNN weights in the image. Use the resulting `pretrained-v3` image for the Agent Platform job.

The trainer supports up to 1000 annotated images and 10 epochs. It starts from COCO-pretrained weights, replaces the class-specific heads for the dataset, and trains on CPU. With 710 selected images, one epoch means 710 optimizer steps. Allow enough job runtime and use a new `--out` prefix for each run.

For all 710 photos in folder `S`, use these training arguments:

```text
--coco=gs://images_prj-d-fotodron-02-7f169c/S/annotations/coco_instance_segmentation.json
--images=gs://images_prj-d-fotodron-02-7f169c/S/images/
--out=gs://images_prj-d-fotodron-02-7f169c/S/runs/maskrcnn-cpu-s-710x1-pretrained-01/
--limit=710
--epochs=1
```

`eligible` in the `COCO_OK` log is the number of annotated images. Missing image files are reported as `SKIP_MISSING_IMAGE` and excluded from that run; `INPUT_OK` shows the actual number used. The output directory must be new. Artifacts are `model.pt`, `training_metrics.json`, and `selected_images.json`.

This is a CPU pilot, not a production training recipe: it resizes images to at most 640 pixels and does not compute validation mAP. Check the Cloud Build and training job logs, set a suitable maximum runtime, and review expected costs before starting the full run.

## Local prediction overlays

Download `model.pt` from the successful run's `--out` folder. Install the CPU PyTorch wheels and the small inference dependencies, then run `predict_maskrcnn_local.py` on a folder. The script scans subfolders and saves annotated copies under the output folder. It analyzes a 640 px copy but writes the overlays on the original full-resolution photos; JPEG outputs are saved at quality 95.

```powershell
py -3.11 -m venv .venv-maskrcnn
.\.venv-maskrcnn\Scripts\python.exe -m pip install --upgrade pip
.\.venv-maskrcnn\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchvision==0.24.1
.\.venv-maskrcnn\Scripts\python.exe -m pip install -r .\requirements-inference.txt
.\.venv-maskrcnn\Scripts\python.exe .\predict_maskrcnn_local.py --weights "C:\path\to\model.pt" --images "C:\path\to\photos" --out "C:\path\to\predictions" --score-threshold 0.25 --mask-threshold 0.3 --limit 3 --tile-size 1536 --overlap 256
```

Tiled inference is the default (`--tile-size 1536 --overlap 256`). Start with `--limit 3`; remove `--limit 3` to process every image after reviewing the overlays. Use `--tile-size 0` to disable tiling.
