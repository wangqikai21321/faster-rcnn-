import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import nms, roi_pool

from faster_rcnn.utils.boxes import box_iou, clip_boxes_to_image, decode_boxes, encode_boxes


def assign_proposals_to_targets(proposals, target):
    """缁欐瘡涓?proposal 鍖归厤 GT锛屽苟鐢熸垚 RoI Head 璁粌鐩爣銆?
    proposals: [N, 4]
    target["boxes"]: [M, 4]
    target["labels"]: [M]
    return labels 涓?0 琛ㄧず background锛?~20 琛ㄧず VOC 绫诲埆銆?    """
    gt_boxes = target["boxes"]
    gt_labels = target["labels"]

    ious = box_iou(proposals, gt_boxes)

    max_iou_per_proposal, matched_gt_idx = ious.max(dim=1)
    matched_labels = gt_labels[matched_gt_idx]
    matched_boxes = gt_boxes[matched_gt_idx]

    labels = matched_labels.clone()
    labels[max_iou_per_proposal < 0.5] = 0

    bbox_targets = encode_boxes(proposals, matched_boxes)

    return labels, matched_gt_idx, bbox_targets


def sample_proposals(
    proposals,
    target,
    batch_size=128,
    positive_fraction=0.25,
):
    gt_boxes = target["boxes"].to(proposals.device)
    gt_labels = target["labels"].to(proposals.device)

    target = {
        **target,
        "boxes": gt_boxes,
        "labels": gt_labels,
    }

    proposals = torch.cat([proposals, gt_boxes], dim=0)

    labels, matched_gt_idx, bbox_targets = assign_proposals_to_targets(
        proposals,
        target,
    )

    positive_indices = torch.where(labels > 0)[0]
    negative_indices = torch.where(labels == 0)[0]

    num_positive = min(
        positive_indices.numel(),
        int(batch_size * positive_fraction),
    )

    num_negative = min(
        negative_indices.numel(),
        batch_size - num_positive,
    )

    positive_perm = torch.randperm(
        positive_indices.numel(),
        device=proposals.device,
    )[:num_positive]

    negative_perm = torch.randperm(
        negative_indices.numel(),
        device=proposals.device,
    )[:num_negative]

    sampled_positive_indices = positive_indices[positive_perm]
    sampled_negative_indices = negative_indices[negative_perm]

    sampled_indices = torch.cat([
        sampled_positive_indices,
        sampled_negative_indices,
    ])

    sampled_proposals = proposals[sampled_indices]
    sampled_labels = labels[sampled_indices]
    sampled_bbox_targets = bbox_targets[sampled_indices]

    return sampled_proposals, sampled_labels, sampled_bbox_targets


def compute_roi_loss(
    class_logits,
    box_regression,
    labels,
    bbox_targets,
):
    """璁＄畻 Fast R-CNN Head 鐨勫垎绫?loss 鍜?bbox 鍥炲綊 loss銆?
    classification loss 瀵规墍鏈夐噰鏍?RoIs 璁＄畻銆?    bbox loss 鍙鍓嶆櫙 RoIs 璁＄畻锛岃儗鏅病鏈夊搴?GT 妗嗐€?    """
    classification_loss = F.cross_entropy(class_logits, labels)

    foreground_mask = labels > 0
    foreground_labels = labels[foreground_mask]

    box_regression = box_regression.reshape(
        box_regression.shape[0],
        -1,
        4,
    )

    if foreground_mask.any():
        box_loss = F.smooth_l1_loss(
            box_regression[foreground_mask, foreground_labels],
            bbox_targets[foreground_mask],
        )
    else:
        box_loss = box_regression.sum() * 0.0

    return classification_loss, box_loss


def postprocess_detections(
    proposals,
    class_logits,
    box_regression,
    image_size,
    score_threshold=0.05,
    nms_threshold=0.5,
    detections_per_image=100,
):
    """鎶?RoI Head 杈撳嚭杞崲鎴愭渶缁堟娴嬬粨鏋溿€?
    class_logits -> softmax scores銆?    box_regression -> 姣忎釜绫诲埆鍚勮嚜 decode 涓€濂?boxes銆?    鏈€鍚庤繃婊や綆鍒嗘锛屽苟鐢?NMS 鍘绘帀閲嶅彔棰勬祴銆?    """
    scores = F.softmax(class_logits, dim=1)
    scores = scores[:, 1:]

    box_regression = box_regression.reshape(
        box_regression.shape[0],
        -1,
        4,
    )
    box_regression = box_regression[:, 1:, :]

    proposals_per_class = proposals[:, None, :].expand_as(box_regression)
    boxes = decode_boxes(
        proposals_per_class.reshape(-1, 4),
        box_regression.reshape(-1, 4),
    )
    boxes = clip_boxes_to_image(boxes, image_size)
    boxes = boxes.reshape(proposals.shape[0], -1, 4)

    num_proposals, num_classes = scores.shape
    labels = torch.arange(1, num_classes + 1, device=scores.device)
    labels = labels.view(1, -1).expand(num_proposals, num_classes)

    boxes = boxes.reshape(-1, 4)
    scores = scores.reshape(-1)
    labels = labels.reshape(-1)

    keep = scores > score_threshold

    boxes = boxes[keep]
    scores = scores[keep]
    labels = labels[keep]

    keep_indices = []
    for class_label in labels.unique():
        class_indices = torch.where(labels == class_label)[0]
        class_keep = nms(
            boxes[class_indices],
            scores[class_indices],
            nms_threshold,
        )
        keep_indices.append(class_indices[class_keep])

    if keep_indices:
        keep = torch.cat(keep_indices)
        keep = keep[scores[keep].argsort(descending=True)]
        keep = keep[:detections_per_image]
    else:
        keep = torch.empty(0, dtype=torch.int64, device=boxes.device)

    return {
        "boxes": boxes[keep],
        "scores": scores[keep],
        "labels": labels[keep],
    }


class RoIHeads(nn.Module):
    """Fast R-CNN 妫€娴嬪ご銆?
    杈撳叆 RPN proposals锛屽湪鍏变韩鐗瑰緛鍥句笂鍋?RoI Pooling銆?    杈撳嚭绫诲埆 logits 鍜屾瘡涓被鍒搴旂殑 bbox deltas銆?    """

    def __init__(
        self,
        output_size=(7, 7),
        spatial_scale=1.0 / 16.0,
        in_channels=512,
        num_classes=21,
        hidden_dim=1024,
        batch_size_per_image=128,
        positive_fraction=0.25,
    ):
        super().__init__()
        self.output_size = output_size
        self.spatial_scale = spatial_scale
        self.num_classes = num_classes

        flattened_dim = in_channels * output_size[0] * output_size[1]
        self.fc1 = nn.Linear(flattened_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.cls_score = nn.Linear(hidden_dim, num_classes)
        self.bbox_pred = nn.Linear(hidden_dim, num_classes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.batch_size_per_image = batch_size_per_image
        self.positive_fraction = positive_fraction

    def forward(self, features, proposals, image_size, target=None):
        """鎵ц RoI Pooling銆佸垎绫诲洖褰掗娴嬶紝骞跺湪璁粌鏃惰绠?loss銆?
        璁粌鏃舵妸 GT boxes 杩藉姞鍒?proposals锛岀‘淇?RoI Head 涓€瀹氱湅鍒版鏍锋湰銆?        鎺ㄧ悊鏃跺彧浣跨敤 RPN proposals銆?        """
        proposals_for_roi = proposals
        target_for_loss = target

        if target is not None:
            proposals_for_roi, labels, bbox_targets = sample_proposals(
                proposals,
                target,
                batch_size=self.batch_size_per_image,
                positive_fraction=self.positive_fraction,
            )

        batch_indices = torch.zeros(
            (proposals_for_roi.shape[0], 1),
            dtype=proposals_for_roi.dtype,
            device=proposals.device,
        )

        rois = torch.cat([batch_indices, proposals_for_roi], dim=1)

        pooled_features = roi_pool(
            features,
            rois,
            output_size=self.output_size,
            spatial_scale=self.spatial_scale,
        )

        x = pooled_features.flatten(start_dim=1)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))

        class_logits = self.cls_score(x)
        bbox_deltas = self.bbox_pred(x)

        losses = {}

        if target_for_loss is not None:
            classification_loss, bbox_loss = compute_roi_loss(
                class_logits,
                bbox_deltas,
                labels,
                bbox_targets,
            )

            losses = {
                "roi_classification_loss": classification_loss,
                "roi_bbox_loss": bbox_loss,
            }

        detections = postprocess_detections(
            proposals_for_roi,
            class_logits,
            bbox_deltas,
            image_size=image_size,
        )

        return class_logits, bbox_deltas, detections, losses
