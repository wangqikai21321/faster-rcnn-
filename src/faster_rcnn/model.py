import torch
from torch import nn

from faster_rcnn.backbone import VGGStyleBackbone
from faster_rcnn.rpn import AnchorGenerator, RegionProposalNetwork
from faster_rcnn.roi_heads import RoIHeads


class FasterRCNN(nn.Module):
    """Educational Faster R-CNN model.

    Single-image path:
        image -> backbone -> RPN -> proposals -> RoI Head

    List-image path:
        loop over images internally and average training losses.
    """

    def __init__(self):
        super().__init__()
        self.backbone = VGGStyleBackbone()
        self.rpn = RegionProposalNetwork(
            in_channels=512,
            anchor_generator=AnchorGenerator(),
        )
        self.roi_heads = RoIHeads()

    def forward(self, images, targets=None):
        """Run Faster R-CNN on one image tensor or a list of image tensors.

        Tensor input keeps the old return format.
        List input returns:
            {
                "outputs": per-image output dictionaries,
                "losses": averaged losses across images,
            }
        """
        if isinstance(images, (list, tuple)):
            return self._forward_list(images, targets)

        target = None
        if targets is not None:
            target = targets[0] if isinstance(targets, (list, tuple)) else targets
        return self._forward_single(images, target)

    def _forward_list(self, images, targets=None):
        if targets is not None and len(images) != len(targets):
            raise ValueError("images and targets must have the same length")

        outputs = []
        for index, image in enumerate(images):
            target = None if targets is None else targets[index]
            outputs.append(self._forward_single(image, target))

        losses = self._average_losses([output["losses"] for output in outputs])
        return {
            "outputs": outputs,
            "losses": losses,
        }

    def _forward_single(self, image, target=None):
        if image.dim() == 3:
            image = image.unsqueeze(0)
        if image.dim() != 4 or image.shape[0] != 1:
            raise ValueError("single-image forward expects [3,H,W] or [1,3,H,W]")

        features = self.backbone(image)

        image_height = image.shape[2]
        image_width = image.shape[3]
        image_size = (image_height, image_width)

        proposals, rpn_losses = self.rpn(
            features,
            image_size=image_size,
            target=target,
        )

        class_logits, box_regression, detections, roi_losses = self.roi_heads(
            features,
            proposals,
            image_size=image_size,
            target=target,
        )

        losses = {}
        losses.update(rpn_losses)
        losses.update(roi_losses)

        return {
            "proposals": proposals,
            "detections": detections,
            "class_logits": class_logits,
            "box_regression": box_regression,
            "losses": losses,
        }

    @staticmethod
    def _average_losses(loss_dicts):
        loss_lists = {}
        for losses in loss_dicts:
            for key, value in losses.items():
                loss_lists.setdefault(key, []).append(value)

        return {
            key: torch.stack(values).mean()
            for key, values in loss_lists.items()
        }
