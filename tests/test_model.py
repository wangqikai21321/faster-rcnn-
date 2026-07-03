import torch

from faster_rcnn.model import FasterRCNN


def test_faster_rcnn_forward_without_targets():
    model = FasterRCNN()
    model.eval()
    images = torch.randn(1, 3, 375, 500)

    out = model(images)

    assert out["proposals"].shape == (300, 4)
    assert set(out["detections"].keys()) == {"boxes", "scores", "labels"}
    assert out["class_logits"].shape == (300, 21)
    assert out["box_regression"].shape == (300, 84)
    assert out["losses"] == {}


def test_faster_rcnn_forward_with_targets():
    model = FasterRCNN()
    model.train()
    images = torch.randn(1, 3, 375, 500)
    targets = [
        {
            "boxes": torch.tensor([
                [100.0, 100.0, 180.0, 180.0],
            ]),
            "labels": torch.tensor([9]),
        }
    ]

    out = model(images, targets=targets)

    assert out["proposals"].ndim == 2
    assert out["proposals"].shape[1] == 4
    assert out["proposals"].shape[0] <= 2000
    assert set(out["detections"].keys()) == {"boxes", "scores", "labels"}
    assert out["class_logits"].shape == (128, 21)
    assert out["box_regression"].shape == (128, 84)
    assert "rpn_objectness_loss" in out["losses"]
    assert "rpn_bbox_loss" in out["losses"]
    assert "roi_classification_loss" in out["losses"]
    assert "roi_bbox_loss" in out["losses"]


def test_faster_rcnn_forward_with_image_list_and_targets():
    model = FasterRCNN()
    model.train()

    images = [
        torch.randn(3, 128, 160),
        torch.randn(3, 160, 128),
    ]
    targets = [
        {
            "boxes": torch.tensor([[20.0, 20.0, 80.0, 90.0]]),
            "labels": torch.tensor([9]),
        },
        {
            "boxes": torch.tensor([[30.0, 30.0, 90.0, 100.0]]),
            "labels": torch.tensor([15]),
        },
    ]

    out = model(images, targets=targets)

    assert len(out["outputs"]) == 2
    assert "rpn_objectness_loss" in out["losses"]
    assert "rpn_bbox_loss" in out["losses"]
    assert "roi_classification_loss" in out["losses"]
    assert "roi_bbox_loss" in out["losses"]
