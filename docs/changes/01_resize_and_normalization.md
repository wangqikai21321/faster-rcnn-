# 01. Resize and Normalization

## What Changed

`VOCDataset` now applies two standard detection preprocessing steps:

```text
1. Resize image while preserving aspect ratio
2. Normalize image tensor with ImageNet mean/std
```

The default resize rule is:

```text
short side -> 600
long side <= 1000
```

Boxes are multiplied by the same resize scale as the image.

## Why This Matters

Object detection models use anchors and feature maps whose sizes are tied to image scale. If images enter the model at arbitrary scales, anchors become harder to interpret and compare.

Resize makes training more stable because the same anchor sizes correspond to similar object sizes across images.

Normalization makes the image distribution closer to what VGG/ResNet-style backbones expect.

## Target Fields

The target dictionary now includes:

```text
original_size: [original_height, original_width]
image_size:    [resized_height, resized_width]
scale_factor:  scalar resize factor
```

The existing `boxes` field is stored in resized image coordinates.

## Shape Example

For VOC image `000005`:

```text
original size: 375 x 500
resized size:  600 x 800
scale factor:  1.6
```

If an original box is:

```text
[10, 20, 30, 40]
```

After resize it becomes:

```text
[16, 32, 48, 64]
```

## Current Limitation

Training, detection visualization, and evaluation all use resized image coordinates. This is valid because predictions and GT boxes are in the same coordinate system.

`detection.py` unnormalizes images only for display. The model still receives normalized tensors.
