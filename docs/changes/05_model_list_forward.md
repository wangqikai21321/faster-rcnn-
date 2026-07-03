# 05. Model List Forward

## 改了什么

- `FasterRCNN.forward` 现在支持两种输入：
  - 单图 tensor: `[1, 3, H, W]` 或 `[3, H, W]`
  - 多图 list: `list[Tensor]`
- `train.py` 不再自己逐张图片调用模型，而是直接调用：

```python
out = model(images, targets=targets)
```

## 为什么改

目标检测里，不同图片的高宽经常不同。分类任务可以把图片 stack 成 `[B, C, H, W]`，但检测任务如果不强行 padding，就更自然地使用：

```text
images:  list[Tensor]
targets: list[dict]
```

这也是 torchvision detection 模型常见的接口风格。

## 输入输出变化

单图输入保持旧格式：

```python
out = model(image.unsqueeze(0), targets=[target])
```

返回：

```text
proposals
detections
class_logits
box_regression
losses
```

list 输入返回：

```text
outputs: 每张图自己的输出字典
losses: batch 内图片 loss 的平均值
```

## 和论文机制的对应

论文机制仍然是逐图产生 anchors、proposals、RoIs 和 detections。这个改动只是让外部训练接口更接近真实检测框架。

## 当前限制

- 内部仍然逐图 forward。
- 还没有实现真正 batched RPN/RoI pooling。
- 这是接口升级，不是速度优化。
