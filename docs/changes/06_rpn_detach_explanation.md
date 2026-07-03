# 06. RPN Proposal Detach Explanation

## 改了什么

本阶段不改代码，只保留并解释 RPN proposal 生成中的 detach：

```python
objectness_logits[0].detach()
bbox_deltas[0].detach()
```

## 为什么保留 detach

RPN proposal 生成包含这些步骤：

```text
decode anchors
clip boxes
按 objectness 排序
截断 top-N
NMS
```

其中排序、截断和 NMS 都是选择操作，不适合作为稳定的可微训练路径。

## RPN 仍然怎么训练

RPN 不依赖 RoI Head 的 loss 穿过 NMS 反向训练。它有自己的两个训练目标：

- `rpn_objectness_loss`: 训练 anchor 是前景还是背景。
- `rpn_bbox_loss`: 只对正 anchor 训练 anchor 到 GT 的 bbox regression。

也就是说，RPN 的主训练信号来自它自己的监督，而不是让 RoI Head loss 穿过 proposal selection。

## 和论文机制的对应

Faster R-CNN 把 RPN 看作产生 candidate object proposals 的网络。RPN 学会提出候选框，Fast R-CNN Head 再对这些候选框做分类和精修。

## 当前限制

- 当前项目保留了教学版单特征层 RPN。
- 没有实现更复杂的端到端 proposal 梯度近似。
- 后续做 FPN 时，detach 逻辑仍然可以保留，重点会转向多层 anchors 和多层 proposals 融合。
