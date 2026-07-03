import torch

from faster_rcnn.rpn import match_anchors_to_targets, assign_rpn_targets


def test_match_anchors_to_targets_labels():
    anchors = torch.tensor([
        [10.0, 10.0, 30.0, 30.0],
        [100.0, 100.0, 120.0, 120.0],
        [15.0, 15.0, 35.0, 35.0],
    ])

    target_boxes = torch.tensor([
        [10.0, 10.0, 30.0, 30.0],
    ])

    matched_gt_idx, labels = match_anchors_to_targets(anchors, target_boxes)

    expected_labels = torch.tensor([1, 0, -1], dtype=torch.int64)
    expected_matched_gt_idx = torch.tensor([0, 0, 0], dtype=torch.int64)

    assert torch.equal(labels, expected_labels)
    assert torch.equal(matched_gt_idx, expected_matched_gt_idx)

def test_assign_rpn_targets_bbox_targets():
    anchors = torch.tensor([
        [10.0, 10.0, 30.0, 30.0],
        [100.0, 100.0, 120.0, 120.0],
    ])

    target_boxes = torch.tensor([
        [10.0, 10.0, 30.0, 30.0],
    ])

    matched_gt_idx, labels, bbox_targets = assign_rpn_targets(anchors, target_boxes)

    expected_first_bbox_target = torch.tensor([0.0, 0.0, 0.0, 0.0])

    assert torch.equal(matched_gt_idx, torch.tensor([0, 0]))
    assert torch.equal(labels, torch.tensor([1, 0]))
    assert torch.allclose(bbox_targets[0], expected_first_bbox_target)
