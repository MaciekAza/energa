# Mask R-CNN: instance-centered crop training for GCP

This package trains one 640x640 crop per annotated COCO instance. The crop is centered on that isolator and keeps its original pixels; no full 11664x8750 frame is shrunk into one training example. COCO polygons become masks. All categories except `_background_` are mapped to model classes, so the I dataset can train LPG_60_5, LWP_8_20, and LWP_8_24.

## Build and run

Upload this flat archive to the code bucket and submit `build-request.json` in Cloud Build APIs Explorer. Then create a custom training pipeline in Agent Platform/Vertex AI with the built Artifact Registry image. Use `GCP_TRAINING_SETUP.md` for exact console clicks and sample arguments.

The container downloads torchvision's COCO-pretrained Mask R-CNN weights while building; training replaces the classifier and mask heads for the dataset classes. Vertex training runs on CPU.

## Crop behavior

Each annotated isolator creates its own centered 640x640 crop. Every other annotated instance visible in that crop is also included with its own polygon and class, so nearby labeled isolators are not treated as background. The same isolator can appear in more than one crop when crops overlap. Background-only crops are off by default. Images smaller than a crop are padded with black pixels.

`tile_images.py` splits inference photos into 640x640 tiles with 128px overlap and writes `tiles.json` mapping each tile back to its source coordinates. Reconstructing predictions on the original photo requires applying those offsets and merging overlapping masks.

This is a pilot, not a validated production model. The script does not compute validation mAP. Start with one short job, inspect logs and crop outputs, then choose a larger run. The model's crop-centered training distribution and sliding-window inference distribution are similar in size but not identical.
