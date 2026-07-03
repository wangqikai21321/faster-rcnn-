import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import nms

from faster_rcnn.rpn.matcher import assign_rpn_targets
from faster_rcnn.rpn.sampler import sample_balanced_positive_negative
from faster_rcnn.utils.boxes import clip_boxes_to_image, decode_boxes


class RPNHead(nn.Module):
    """RPN prediction head.

    Input features: [B, C, H, W]
    objectness logits: [B, A, H, W]
    bbox deltas: [B, A*4, H, W]
    """

    def __init__(self, in_channels, num_anchors):
        super().__init__()
        self.in_channels = in_channels
        self.num_anchors = num_anchors

        self.conv = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.relu = nn.ReLU(inplace=True)
        self.objectness_logits = nn.Conv2d(in_channels, num_anchors, kernel_size=1)
        self.bbox_deltas = nn.Conv2d(in_channels, num_anchors * 4, kernel_size=1)

    def forward(self, features):
        x = self.relu(self.conv(features))
        objectness_logits = self.objectness_logits(x)
        bbox_deltas = self.bbox_deltas(x)
        return objectness_logits, bbox_deltas


def flatten_objectness_logits(objectness_logits):
    """[B, A, H, W] -> [B, H*W*A]."""
    objectness_logits = objectness_logits.permute(0, 2, 3, 1)
    return objectness_logits.reshape(objectness_logits.shape[0], -1)


def flatten_bbox_deltas(bbox_deltas, num_anchors):
    """[B, A*4, H, W] -> [B, H*W*A, 4]."""
    batch_size, _, height, width = bbox_deltas.shape
    bbox_deltas = bbox_deltas.reshape(
        batch_size,
        num_anchors,
        4,
        height,
        width,
    )
    bbox_deltas = bbox_deltas.permute(0, 3, 4, 1, 2)
    return bbox_deltas.reshape(batch_size, -1, 4)


def compute_rpn_loss(
    objectness_logits,
    bbox_deltas,
    labels,
    bbox_targets,
    positive_mask,
    negative_mask,
):
    sampled_mask = positive_mask | negative_mask

    objectness_loss = F.binary_cross_entropy_with_logits(
        objectness_logits[sampled_mask],
        labels[sampled_mask].float(),
    )

    bbox_loss = F.smooth_l1_loss(
        bbox_deltas[positive_mask],
        bbox_targets[positive_mask],
    )

    return objectness_loss, bbox_loss


def generate_proposals(
    anchors,
    objectness_logits,
    bbox_deltas,
    image_size,
    pre_nms_top_n=6000,
    post_nms_top_n=1000,
    nms_threshold=0.7,
):
    proposals = decode_boxes(anchors, bbox_deltas)
    proposals = clip_boxes_to_image(proposals, image_size)

    scores = torch.sigmoid(objectness_logits)

    num_top = min(pre_nms_top_n, scores.numel())
    top_indices = scores.argsort(descending=True)[:num_top]

    proposals = proposals[top_indices]
    scores = scores[top_indices]

    keep = nms(proposals, scores, nms_threshold)
    keep = keep[:post_nms_top_n]

    proposals = proposals[keep]
    scores = scores[keep]
    return proposals, scores


class RegionProposalNetwork(nn.Module):
    """Generate proposals and RPN losses from one feature map."""

    def __init__(
        self,
        in_channels,
        anchor_generator,
        batch_size_per_image=256,
        positive_fraction=0.5,
        pre_nms_top_n=None,
        post_nms_top_n=None,
        pre_nms_top_n_train=12000,
        post_nms_top_n_train=2000,
        pre_nms_top_n_test=6000,
        post_nms_top_n_test=300,
        nms_threshold=0.7,
    ):
        super().__init__()

        if pre_nms_top_n is not None:
            pre_nms_top_n_train = pre_nms_top_n
            pre_nms_top_n_test = pre_nms_top_n
        if post_nms_top_n is not None:
            post_nms_top_n_train = post_nms_top_n
            post_nms_top_n_test = post_nms_top_n

        self.anchor_generator = anchor_generator
        self.batch_size_per_image = batch_size_per_image
        self.positive_fraction = positive_fraction
        self.pre_nms_top_n_train = pre_nms_top_n_train
        self.post_nms_top_n_train = post_nms_top_n_train
        self.pre_nms_top_n_test = pre_nms_top_n_test
        self.post_nms_top_n_test = post_nms_top_n_test
        self.nms_threshold = nms_threshold

        num_anchors = len(anchor_generator.sizes) * len(anchor_generator.ratios)
        self.head = RPNHead(in_channels, num_anchors)

    def get_proposal_top_n(self):
        if self.training:
            return self.pre_nms_top_n_train, self.post_nms_top_n_train
        return self.pre_nms_top_n_test, self.post_nms_top_n_test

    def forward(self, features, image_size, target=None):
        _, _, feature_height, feature_width = features.shape

        anchors = self.anchor_generator.generate_anchors(
            feature_height,
            feature_width,
        ).to(features.device)

        objectness_logits, bbox_deltas = self.head(features)
        objectness_logits = flatten_objectness_logits(objectness_logits)
        bbox_deltas = flatten_bbox_deltas(
            bbox_deltas,
            num_anchors=len(self.anchor_generator.sizes) * len(self.anchor_generator.ratios),
        )

        pre_nms_top_n, post_nms_top_n = self.get_proposal_top_n()

        proposals, scores = generate_proposals(
            anchors,
            objectness_logits[0].detach(),
            bbox_deltas[0].detach(),
            image_size=image_size,
            pre_nms_top_n=pre_nms_top_n,
            post_nms_top_n=post_nms_top_n,
            nms_threshold=self.nms_threshold,
        )

        losses = {}

        if target is not None:
            matched_gt_idx, anchor_labels, bbox_targets = assign_rpn_targets(
                anchors,
                target["boxes"].to(features.device),
            )

            positive_mask, negative_mask = sample_balanced_positive_negative(
                anchor_labels,
                batch_size=self.batch_size_per_image,
                positive_fraction=self.positive_fraction,
            )

            objectness_loss, bbox_loss = compute_rpn_loss(
                objectness_logits,
                bbox_deltas,
                anchor_labels.unsqueeze(0),
                bbox_targets.unsqueeze(0),
                positive_mask.unsqueeze(0),
                negative_mask.unsqueeze(0),
            )

            losses = {
                "rpn_objectness_loss": objectness_loss,
                "rpn_bbox_loss": bbox_loss,
            }

        return proposals, losses
