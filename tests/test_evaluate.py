import torch

from faster_rcnn.evaluate import evaluate_class, evaluate_map, voc07_ap


def test_voc07_ap_perfect_precision_recall():
    recalls = torch.tensor([1.0])
    precisions = torch.tensor([1.0])

    assert abs(voc07_ap(recalls, precisions) - 1.0) < 1e-6


def test_evaluate_class_counts_true_positive_and_false_positive():
    detections = [
        {
            "image_id": "a",
            "box": torch.tensor([0.0, 0.0, 10.0, 10.0]),
            "score": torch.tensor(0.9),
            "label": torch.tensor(1),
        },
        {
            "image_id": "a",
            "box": torch.tensor([0.0, 0.0, 10.0, 10.0]),
            "score": torch.tensor(0.8),
            "label": torch.tensor(1),
        },
    ]
    ground_truths = {
        1: {
            "a": {
                "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
            }
        }
    }

    result = evaluate_class(detections, ground_truths, class_id=1, iou_threshold=0.5)

    assert result["num_gt"] == 1
    assert result["num_detections"] == 2
    assert torch.equal(result["recalls"], torch.tensor([1.0, 1.0]))
    assert torch.equal(result["precisions"], torch.tensor([1.0, 0.5]))
    assert abs(result["ap"] - 1.0) < 1e-6


def test_evaluate_map_ignores_classes_without_ground_truth():
    detections = [
        {
            "image_id": "a",
            "box": torch.tensor([0.0, 0.0, 10.0, 10.0]),
            "score": torch.tensor(0.9),
            "label": torch.tensor(1),
        }
    ]
    ground_truths = {
        1: {
            "a": {
                "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
            }
        }
    }

    map_value, class_results = evaluate_map(detections, ground_truths)

    assert abs(map_value - 1.0) < 1e-6
    assert abs(class_results[1]["ap"] - 1.0) < 1e-6
    assert class_results[2]["ap"] is None
