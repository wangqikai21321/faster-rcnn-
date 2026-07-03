# 03. RPN Train/Test Top-N

## What Changed

`RegionProposalNetwork` now has separate top-N settings for training and evaluation:

```text
train: pre_nms_top_n=12000, post_nms_top_n=2000
test:  pre_nms_top_n=6000,  post_nms_top_n=300
```

The active setting is selected with:

```python
self.training
```

## Why This Matters

During training, RoI Head needs enough candidate regions so it can sample useful positive and negative RoIs. Keeping more proposals increases the chance that objects are covered.

During inference, keeping too many proposals is slower and produces many redundant boxes. The test setting keeps fewer proposals before final detection.

## Compatibility

The old constructor arguments are still supported:

```python
pre_nms_top_n
post_nms_top_n
```

If provided, they set both train and test values. This keeps older tests and debug code easy to run.

## Shape Impact

In model training mode:

```text
out["proposals"]: [K, 4], K <= 2000
```

In model eval mode:

```text
out["proposals"]: [300, 4]
```

`post_nms_top_n` is an upper bound. If NMS removes many boxes, the final number of proposals can be smaller.

RoI Head training output remains sampled to 128 RoIs by default, so `class_logits` and `box_regression` training shapes stay:

```text
class_logits:   [128, 21]
box_regression: [128, 84]
```
