# GCP setup: one centered crop per annotated insulator

This package trains Mask R-CNN on COCO polygons. For every labeled insulator, it makes one 640x640 crop centered on that instance. Any other labeled insulators visible in the crop are also passed with their masks and classes. Background-only crops are off. COCO categories except `_background_` become model classes.

## Data

Use the existing I dataset:

- COCO: `gs://images_prj-d-fotodron-02-7f169c/I/annotations/coco_instance_segmentation.json`
- Images: `gs://images_prj-d-fotodron-02-7f169c/I/images/`

Expected categories are `LPG_60_5`, `LWP_8_20`, and `LWP_8_24`. The selected-image log `COCO_OK` must show all three before training.

## 1. Upload the code ZIP

Upload `maskrcnn_cpu_pilot_ready.zip` to bucket `images_code_prj-d-fotodron-02-7f169c` at the object path `maskrcnn_cpu_pilot_ready.zip`. The archive is flat: `train.py` and `Dockerfile` are at its root. Do not upload a parent folder wrapped around those files.

## 2. Build the container

1. In project `prj-d-fotodron-02-7f169c`, open the Google Cloud Build API method `projects.locations.builds.create` and choose **Try it!**.
2. Set `parent` to `projects/prj-d-fotodron-02-7f169c/locations/europe-central2` and `projectId` to `prj-d-fotodron-02-7f169c`.
3. Paste `build-request.json` as the request body. Confirm source bucket/object match where you uploaded the ZIP. The image URI must match in `steps[0].args` after `-t` and in `images`:
   `europe-central2-docker.pkg.dev/prj-d-fotodron-02-7f169c/dockertest/izolatory-maskrcnn:cpu-test-01`
4. Authorize with Google OAuth and click **Execute**. Wait for **SUCCESS** under **Cloud Build > History**. The build downloads and caches torchvision's COCO-pretrained Mask R-CNN weights; it may take a while.

## 3. Start the Vertex AI training pipeline

Current console path: search for **Training pipelines** in the GCP console (Agent Platform/Vertex AI), click **Create**, select **No managed dataset**, then **Custom training (advanced)**. This creates the custom training job described by older guides as **Custom jobs**.

On Model details choose **Train new model** and name it. On Training container choose **Custom container** and enter the image URI above. Leave model output blank because the script writes to `--out`. Disable hyperparameter tuning.

For the first small run, use region `europe-central2`, one worker, machine `n1-standard-4`, no GPU. In Arguments, add each argument on its own line:

```text
--coco=gs://images_prj-d-fotodron-02-7f169c/I/annotations/coco_instance_segmentation.json
--images=gs://images_prj-d-fotodron-02-7f169c/I/images/
--out=gs://images_prj-d-fotodron-02-7f169c/I/runs/instance-crops-smoke-01/
--limit=3
--epochs=1
--orientation=exif
--tile-size=640
--max-tiles-per-image=0
--background-tiles-per-image=0
```

Use a new empty `--out` prefix for every run. `--limit=3` is a smoke test, not a quality evaluation. Check logs for `COCO_OK` (all three classes), `TILED_DATA_OK`, and `TRAINING_STARTED`. Ensure the selected crop count fits the job runtime; one crop is created for every labeled instance in selected photos.

The training service account needs read access to the I data and write access to the output prefix. If the project requires CMEK, use the KMS key and service account assigned by the project administrator. Then continue through the remaining wizard steps and click **Start training**.

## 4. Review and expand

Training artifacts are saved under `--out`: `model.pt`, `training_metrics.json`, and `selected_images.json`. The metrics are training losses; this pilot does not compute validation mAP. After reviewing the short run and confirming all classes are represented, create another job with a new output prefix and increase `--limit` (up to 1000 annotated source images) and then `--epochs` (up to 10). Each annotated instance produces its own crop, so step count depends on annotations, not just source image count. Set an appropriate maximum runtime and review costs before starting.

## Inference crops

`tile_images.py` divides large photos into 640x640 grid tiles with 128 px overlap and writes `tiles.json` with source offsets. Applying predictions back to the full photo requires adding these offsets and merging overlapping masks; the script only prepares tiles and does not run inference.
