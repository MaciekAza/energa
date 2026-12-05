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
