# Change Summary

This document records major changes made after the first educational Faster R-CNN pipeline was completed.

## 01. Resize and Normalization

- Files changed: `src/faster_rcnn/data.py`, `src/faster_rcnn/detection.py`, `tests/test_data.py`
- New behavior: VOC images are resized before tensor conversion, boxes are scaled by the same factor, and images are normalized with ImageNet mean/std.
- New target fields:
  - `original_size`: original `[height, width]`
  - `image_size`: transformed `[height, width]`
  - `scale_factor`: resize scale applied to boxes
- Why: Faster R-CNN-style training normally uses a controlled image scale so anchors and feature map sizes are more consistent.
- Tests:
  - `test_compute_resize_size_respects_min_and_max`
  - `test_resize_image_and_target_scales_boxes`
  - `test_image_to_normalized_tensor_shape_and_dtype`

## 02. VGG-style Backbone

- Files changed: `src/faster_rcnn/backbone.py`, `src/faster_rcnn/model.py`, `tests/test_backbone.py`
- New behavior: `FasterRCNN` now uses `VGGStyleBackbone` by default.
- Kept behavior: `SimpleBackbone` remains available for lightweight debugging.
- Output contract: backbone output remains `[B, 512, H/16, W/16]`.
- Why: Faster R-CNN relies on a deeper shared convolutional feature extractor; this moves the teaching model closer to the original paper while preserving downstream RPN/RoI interfaces.

## 03. RPN Train/Test Top-N

- Files changed: `src/faster_rcnn/rpn.py`, `tests/test_rpn.py`, `tests/test_model.py`
- New behavior: RPN now uses different proposal counts in training and evaluation modes.
- Defaults:
  - train: `pre_nms_top_n=12000`, `post_nms_top_n=2000`
  - test: `pre_nms_top_n=6000`, `post_nms_top_n=300`
- Why: training benefits from more candidate proposals, while inference keeps fewer boxes for speed and cleaner postprocessing.

## 04. VOC mAP@0.5 Evaluation

- Files changed: `src/faster_rcnn/evaluate.py`, `tests/test_evaluate.py`
- New behavior: the project can compute VOC07 11-point AP per class and mAP@0.5.
- New command:
  - `python src\faster_rcnn\evaluate.py --checkpoint runs\train\model.pt`
- Core mechanism: detections are sorted by score, matched to GT boxes by IoU, and counted as TP/FP.
- Current limit: this is a correctness/debug evaluation path, not an optimized evaluator.

## 05. Model List Forward

- Files changed: `src/faster_rcnn/model.py`, `src/faster_rcnn/train.py`, deleted old `scripts/*.py`, `tests/test_model.py`
- New behavior: `FasterRCNN.forward` now accepts `list[Tensor]` and `list[dict]`.
- Training change: `train.py` now calls `model(images, targets)` directly.
- Output change for list input:
  - `outputs`: per-image model outputs
  - `losses`: averaged losses across the images in the batch
- Why: detection images often have different sizes, so DataLoader keeps them as a list instead of stacking them.

## 06. RPN Proposal Detach

- Files changed: documentation only.
- Behavior kept: RPN proposal generation still uses detached objectness logits and bbox deltas before decode/sort/NMS.
- Why: proposal selection contains ranking, truncation, and NMS; these are selection operations rather than the main differentiable RPN training objective.
- Training signal kept: RPN is still trained by `rpn_objectness_loss` and `rpn_bbox_loss`.

## 07. Module Reorganization

- Files changed: `src/faster_rcnn/rpn/`, `src/faster_rcnn/roi_heads/`, `src/faster_rcnn/utils/`, source imports, tests.
- New structure: RPN code is grouped under `rpn/`, RoI Head code under `roi_heads/`, and shared box geometry under `utils/`.
- Removed old flat files: `anchors.py`, `boxes.py`, `matcher.py`, `rpn.py`, `roi_heads.py`, `sampler.py`.
- Compatibility kept:
  - `from faster_rcnn.rpn import RegionProposalNetwork, RPNHead`
  - `from faster_rcnn.roi_heads import RoIHeads, postprocess_detections`
- Why: the package layout now mirrors Faster R-CNN's paper modules more clearly without changing model behavior.
