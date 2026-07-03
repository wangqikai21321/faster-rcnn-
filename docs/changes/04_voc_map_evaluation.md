# 04. VOC mAP Evaluation

## 改了什么

- 新增 `src/faster_rcnn/evaluate.py`。
- 新增 `tests/test_evaluate.py`。
- 支持 VOC07 11-point AP 和 mAP@0.5。

## 为什么改

单张图片可视化只能告诉我们“看起来有没有框”。mAP 会把整个验证集上的检测结果变成一个更客观的数值：

- TP: 预测框和某个 GT 框 IoU >= 0.5，并且这个 GT 还没有被匹配过。
- FP: 预测框 IoU 不够，或者重复检测同一个 GT。
- FN: 某个 GT 没有被任何预测框成功匹配。

## 输入输出变化

评估入口：

```powershell
python src\faster_rcnn\evaluate.py --checkpoint runs\train\model.pt
```

核心中间数据：

- detections: 每个预测包含 `image_id`, `box`, `score`, `label`
- ground_truths: 按类别和图片整理的 GT boxes
- 输出: 每个类别 AP，以及最终 `mAP@0.50`

## 和论文机制的对应

Faster R-CNN 论文最终比较的是检测性能，不只是 loss。VOC mAP@0.5 是 VOC 时代目标检测最常用的评估方式之一。

## 当前限制

- 第一版只实现 VOC07 11-point AP。
- 没有做高速批量评估。
- 当前模型还没有预训练 backbone，所以 mAP 数值本身不会高。
