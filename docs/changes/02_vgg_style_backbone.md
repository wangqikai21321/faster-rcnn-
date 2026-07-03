# 02. VGG-style Backbone

## What Changed

The model now uses `VGGStyleBackbone` by default.

`SimpleBackbone` is still kept in the codebase as a lightweight fallback.

## Why This Matters

The original Faster R-CNN paper uses a deeper shared convolutional network, such as a VGG-style backbone, before RPN and Fast R-CNN heads.

The backbone is important because both RPN and RoI Head read from the same feature map:

```text
image -> backbone feature -> RPN
                         -> RoI Head
```

Better shared features usually mean better proposals and better classification.

## Output Shape Contract

The new backbone preserves the same downstream contract:

```text
input:  [B, 3, H, W]
output: [B, 512, H/16, W/16]
```

Keeping stride 16 means the existing anchor generator and RoI pooling spatial scale can continue to work:

```text
anchor stride = 16
roi_pool spatial_scale = 1 / 16
```

## Current Limitation

This is a hand-written VGG-style network, not an official pretrained VGG16 model. It is enough for mechanism learning, but it will not reach paper-level performance without pretraining and longer training.
