# RPN 机制复盘

这份文档用于把当前代码中的 RPN 实现和 Faster R-CNN 论文机制对应起来。目标不是继续堆训练功能，而是确认每一步为什么存在、输入输出是什么、训练信号来自哪里。

## 1. RPN 在 Faster R-CNN 中的位置

完整主链路是：

```text
image
-> backbone feature map
-> anchors
-> RPNHead
-> RPN losses / proposals
-> RoI Head
```

RPN 的任务不是判断具体类别，而是回答两个问题：

```text
1. 这个 anchor 附近有没有物体？
2. 如果有，anchor 应该怎么修正成更接近 GT box 的框？
```

所以 RPN 输出的是：

```text
objectness logits: 前景/背景分数
bbox deltas: anchor 到目标框的偏移量
```

## 2. Anchor 生成

对应代码：

```text
src/faster_rcnn/anchors.py
```

当前默认配置：

```python
sizes = (128, 256, 512)
ratios = (0.5, 1.0, 2.0)
stride = 16
```

含义：

```text
每个 feature map 位置生成 3 * 3 = 9 个 anchors
feature map 上相邻两个位置对应原图上 16 像素间隔
```

生成过程分两步：

```text
generate_base_anchors()
    生成中心在 (0, 0) 的 9 个基础 anchors

generate_anchors(feature_height, feature_width)
    把基础 anchors 平移到 feature map 的每个位置
```

如果 feature map 是 `[H, W]`，最终 anchors 数量是：

```text
H * W * 9
```

例如 VOC 第一张图经过当前 backbone 后 feature map 是约 `[23, 31]`，anchors 数量是：

```text
23 * 31 * 9 = 6417
```

## 3. Anchor 和 GT 的匹配

对应代码：

```text
src/faster_rcnn/matcher.py
```

核心函数：

```python
match_anchors_to_targets()
assign_rpn_targets()
```

匹配规则：

```text
IoU >= 0.7  -> positive anchor
IoU <  0.3  -> negative anchor
中间区域    -> ignore
```

同时有一个重要补充规则：

```python
anchor_labels[best_anchor_idx_per_gt] = 1
```

含义是：

```text
每个 GT box 至少分配一个 IoU 最高的 anchor 作为正样本
```

这和 RoI Head 的做法不同：

```text
RPN 阶段：
    不把 GT box 加入 anchors
    而是强制每个 GT 至少有一个正 anchor

RoI Head 阶段：
    会把 GT boxes 追加到 proposals
    确保 RoI Head 至少看到正 RoI
```

## 4. RPN bbox_targets 怎么来

对应代码：

```text
src/faster_rcnn/boxes.py
src/faster_rcnn/matcher.py
```

RPN bbox target 来自：

```python
matched_gt_boxes = target_boxes[matched_gt_idx_per_anchor]
bbox_targets = encode_boxes(anchors, matched_gt_boxes)
```

也就是：

```text
每个 anchor 先找到一个匹配的 GT box
再计算 anchor -> matched GT box 的偏移量
```

偏移格式是：

```text
[dx, dy, dw, dh]
```

其中：

```text
dx, dy: 中心点相对移动
dw, dh: 宽高比例的 log 变化
```

注意：

```text
所有 anchors 都会计算 bbox_targets
但 RPN bbox loss 只在正 anchors 上计算
```

负 anchors 没有目标框意义，所以不参与 bbox regression loss。

## 5. RPNHead 输出什么

对应代码：

```text
src/faster_rcnn/rpn.py
```

当前 `RPNHead` 输入：

```text
features: [B, 512, H, W]
```

输出：

```text
objectness_logits: [B, A, H, W]
bbox_deltas:      [B, A*4, H, W]
```

其中：

```text
A = 每个位置的 anchor 数量 = 9
```

flatten 后：

```text
objectness_logits: [B, H*W*A]
bbox_deltas:       [B, H*W*A, 4]
```

这样它们就能和 `anchors: [H*W*A, 4]` 一一对应。

## 6. RPN loss 怎么算

对应代码：

```python
compute_rpn_loss()
```

RPN 有两个 loss：

```text
rpn_objectness_loss
rpn_bbox_loss
```

### objectness loss

使用正负 anchors：

```python
sampled_mask = positive_mask | negative_mask
```

训练目标：

```text
positive anchor -> 1
negative anchor -> 0
ignore anchor   -> 不参与
```

损失函数：

```python
binary_cross_entropy_with_logits()
```

它训练的是：

```text
RPN 是否能判断 anchor 附近有没有物体
```

### bbox loss

只使用正 anchors：

```python
bbox_deltas[positive_mask]
bbox_targets[positive_mask]
```

损失函数：

```python
smooth_l1_loss()
```

它训练的是：

```text
RPN 是否能把正 anchor 修正到对应 GT box
```

## 7. RPN 采样

对应代码：

```text
src/faster_rcnn/sampler.py
```

默认：

```text
batch_size_per_image = 256
positive_fraction = 0.5
```

含义：

```text
每张图最多采样 256 个 anchors 训练 RPN
其中最多 128 个正 anchors
剩下用负 anchors 补齐
```

采样的目的：

```text
anchors 数量非常多，负样本远多于正样本
如果不采样，训练会被背景 anchors 淹没
```

## 8. Proposals 怎么生成

对应代码：

```python
generate_proposals()
```

流程：

```text
anchors + predicted bbox_deltas
-> decode_boxes
-> clip_boxes_to_image
-> sigmoid(objectness_logits)
-> 按 objectness score 排序
-> 取 pre_nms_top_n
-> NMS
-> 取 post_nms_top_n
```

输出：

```text
proposals: [K, 4]
scores:    [K]
```

当前默认：

```text
pre_nms_top_n = 6000
post_nms_top_n = 300
nms_threshold = 0.7
```

注意：

```python
objectness_logits[0].detach()
bbox_deltas[0].detach()
```

当前实现会 detach proposals 生成路径。

原因：

```text
排序、截断、NMS 都不适合作为可微训练路径
RoI Head 不通过 proposal 选择步骤反传到 RPN
RPN 由自己的 rpn_objectness_loss 和 rpn_bbox_loss 训练
```

## 9. 哪些 tensor 参与训练，哪些只参与后处理

参与 RPN 训练：

```text
objectness_logits
bbox_deltas
anchor_labels
bbox_targets
positive_mask
negative_mask
```

只用于生成候选区域：

```text
proposals
scores
```

关键区别：

```text
RPN loss 使用 dense anchors 上的预测
RoI Head 使用 RPN 生成的 sparse proposals
```

## 10. 当前实现和论文完整实现的差异

当前实现是教学版，主要差异：

```text
1. Backbone 是简单 CNN，不是论文中的 VGG-style 网络。
2. 当前只处理单图 forward，多图 batch 在 train.py 中逐张 forward 后聚合 loss。
3. RPN proposal 生成路径 detach，简化训练图。
4. 没有实现论文级 mAP 评估。
5. 没有区分 train/test 不同 pre_nms_top_n 配置。
6. 没有做图像 resize 和标准 normalization。
```

这些差异不影响理解核心机制：

```text
anchor -> match GT -> RPN loss -> decode proposals -> NMS
```

## 11. RPN 复盘结论

RPN 可以被理解成：

```text
在 feature map 的每个位置摆放多个 anchors
用一个小网络判断每个 anchor 是否接近物体
并预测每个 anchor 到 GT box 的修正量
最后把高分 anchors 解码成 proposals
```

一句话总结：

```text
RPN 负责“哪里可能有物体”，但不负责“物体具体是什么类别”。
```

类别识别和进一步精修框由后面的 RoI Head 完成。
