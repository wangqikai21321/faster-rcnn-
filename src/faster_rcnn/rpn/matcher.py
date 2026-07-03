import torch

from faster_rcnn.utils.boxes import box_iou, encode_boxes


def match_anchors_to_targets(
    anchors,
    target_boxes,
    positive_iou_threshold=0.7,
    negative_iou_threshold=0.3,
):
    """缁欐瘡涓?anchor 鍖归厤涓€涓?GT锛屽苟鐢熸垚 RPN 鍒嗙被鏍囩銆?
    anchors: [N, 4]
    target_boxes: [M, 4]
    return:
        matched_gt_idx_per_anchor: [N]
        anchor_labels: [N]锛?=positive锛?=negative锛?1=ignore
    """
    ious = box_iou(anchors, target_boxes)

    max_iou_per_anchor, matched_gt_idx_per_anchor = ious.max(dim=1)
    _, best_anchor_idx_per_gt = ious.max(dim=0)

    anchor_labels = torch.full(
        (anchors.shape[0],),
        fill_value=-1,
        dtype=torch.int64,
        device=anchors.device,
    )

    anchor_labels[max_iou_per_anchor < negative_iou_threshold] = 0
    anchor_labels[max_iou_per_anchor >= positive_iou_threshold] = 1
    anchor_labels[best_anchor_idx_per_gt] = 1

    return matched_gt_idx_per_anchor, anchor_labels


def assign_rpn_targets(anchors, target_boxes):
    """涓?RPN 璁粌鍑嗗鍒嗙被鏍囩鍜?bbox regression targets銆?
    return:
        matched_gt_idx_per_anchor: [N]
        anchor_labels: [N]锛?/0/-1 鍒嗗埆琛ㄧず姝ｆ牱鏈?璐熸牱鏈?蹇界暐
        bbox_targets: [N, 4]锛宎nchor 鍒板尮閰?GT 鐨?[dx, dy, dw, dh]
    """
    matched_gt_idx_per_anchor, anchor_labels = match_anchors_to_targets(
        anchors=anchors,
        target_boxes=target_boxes,
    )

    matched_gt_boxes = target_boxes[matched_gt_idx_per_anchor]
    bbox_targets = encode_boxes(anchors, matched_gt_boxes)

    return matched_gt_idx_per_anchor, anchor_labels, bbox_targets
