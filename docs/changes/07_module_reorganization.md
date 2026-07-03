# 07. Module Reorganization

## 改了什么

把原来平铺在 `src/faster_rcnn/` 下的 RPN、RoI Head 和共享 box 工具整理成三个子包：

```text
faster_rcnn/
  rpn/
  roi_heads/
  utils/
```

## 为什么这样拆

RPN 和 RoI Head 是 Faster R-CNN 的两个核心阶段，拆成独立目录后更容易按论文模块理解：

- `rpn/`: anchors、anchor/GT 匹配、RPN 采样、RPNHead、proposal generation。
- `roi_heads/`: proposal/GT 匹配、RoI sampling、RoI Pooling、分类与 bbox 精修、最终 detection 后处理。
- `utils/`: 两边都会用到的通用几何工具，例如 IoU、bbox encode/decode、clip boxes。

## 关键概念对应

- anchors: 在 `rpn/anchors.py` 中生成，是 RPN 的候选参考框。
- proposals: 在 `rpn/rpn.py` 中由 anchors + RPN bbox deltas 解码并经过 NMS 得到。
- RoIs: 在 `roi_heads/roi_heads.py` 中送入 RoI Pooling 的 proposals。
- detections: 在 `roi_heads/roi_heads.py` 中由分类分数、bbox regression 和 NMS 后处理得到。

## 为什么 boxes 放 utils

`boxes.py` 同时服务 RPN 和 RoI Head：

- RPN 用它计算 anchor/GT IoU、encode anchor 到 GT 的回归目标、decode proposals。
- RoI Head 用它计算 proposal/GT IoU、encode proposal 到 GT 的回归目标、decode final boxes。

因此它不是 RPN 私有，也不是 RoI Head 私有，放入 `utils/` 更清楚。

## 当前行为

本次只改变文件组织和 import 路径，不改变训练逻辑、loss 计算、proposal 生成、RoI Head 行为。
