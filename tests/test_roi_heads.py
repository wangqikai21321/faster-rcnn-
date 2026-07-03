import torch

from faster_rcnn.roi_heads import (
    RoIHeads,
    assign_proposals_to_targets,
    compute_roi_loss,
    postprocess_detections,
    sample_proposals,
)


def test_roi_heads_output_shapes():
    roi_heads = RoIHeads()

    features = torch.randn(1, 512, 24, 32)
    proposals = torch.tensor([
        [0.0, 0.0, 100.0, 100.0],
        [50.0, 50.0, 200.0, 200.0],
    ])

    class_logits, bbox_deltas, detections, losses = roi_heads(
        features,
        proposals,
        image_size=(384, 512),
    )

    assert class_logits.shape == (2, 21)
    assert bbox_deltas.shape == (2, 84)
    assert set(detections.keys()) == {"boxes", "scores", "labels"}
    assert losses == {}


def test_assign_proposals_to_targets():
    proposals = torch.tensor([
        [0.0, 0.0, 10.0, 10.0],
        [100.0, 100.0, 120.0, 120.0],
    ])
    target = {
        "boxes": torch.tensor([
            [0.0, 0.0, 10.0, 10.0],
        ]),
        "labels": torch.tensor([9]),
    }

    labels, matched_gt_idx, bbox_targets = assign_proposals_to_targets(
        proposals,
        target,
    )

    assert torch.equal(labels, torch.tensor([9, 0]))
    assert torch.equal(matched_gt_idx, torch.tensor([0, 0]))
    assert torch.allclose(bbox_targets[0], torch.tensor([0.0, 0.0, 0.0, 0.0]))


def test_sample_proposals():
    torch.manual_seed(0)

    proposals = torch.tensor([
        [0.0, 0.0, 10.0, 10.0],
        [100.0, 100.0, 120.0, 120.0],
    ])
    target = {
        "boxes": torch.tensor([
            [0.0, 0.0, 10.0, 10.0],
        ]),
        "labels": torch.tensor([9]),
    }

    sampled_proposals, labels, bbox_targets = sample_proposals(
        proposals,
        target,
        batch_size=4,
        positive_fraction=0.25,
    )

    assert sampled_proposals.shape == (2, 4)
    assert torch.equal(labels, torch.tensor([9, 0]))
    assert bbox_targets.shape == (2, 4)


def test_compute_roi_loss():
    class_logits = torch.zeros(2, 21)
    box_regression = torch.zeros(2, 84)

    labels = torch.tensor([9, 0])
    bbox_targets = torch.zeros(2, 4)

    classification_loss, box_loss = compute_roi_loss(
        class_logits,
        box_regression,
        labels,
        bbox_targets,
    )

    assert torch.allclose(classification_loss, torch.tensor(3.0445), atol=1e-4)
    assert torch.allclose(box_loss, torch.tensor(0.0))


def test_roi_heads_forward_with_target_returns_losses():
    roi_heads = RoIHeads(batch_size_per_image=4, positive_fraction=0.25)

    features = torch.randn(1, 512, 24, 32)
    proposals = torch.tensor([
        [0.0, 0.0, 100.0, 100.0],
        [1.0, 1.0, 101.0, 101.0],
        [2.0, 2.0, 102.0, 102.0],
        [50.0, 50.0, 150.0, 150.0],
        [200.0, 200.0, 250.0, 250.0],
        [260.0, 260.0, 300.0, 300.0],
    ])
    target = {
        "boxes": torch.tensor([
            [0.0, 0.0, 100.0, 100.0],
        ]),
        "labels": torch.tensor([9]),
    }

    class_logits, bbox_deltas, detections, losses = roi_heads(
        features,
        proposals,
        image_size=(384, 512),
        target=target,
    )

    assert class_logits.shape == (4, 21)
    assert bbox_deltas.shape == (4, 84)
    assert set(detections.keys()) == {"boxes", "scores", "labels"}
    assert "roi_classification_loss" in losses
    assert "roi_bbox_loss" in losses


def test_postprocess_detections_applies_score_threshold_and_nms():
    proposals = torch.tensor([
        [0.0, 0.0, 10.0, 10.0],
        [1.0, 1.0, 11.0, 11.0],
    ])
    class_logits = torch.zeros(2, 21)
    class_logits[0, 9] = 5.0
    class_logits[1, 9] = 4.0
    box_regression = torch.zeros(2, 84)

    detections = postprocess_detections(
        proposals,
        class_logits,
        box_regression,
        image_size=(100, 100),
        score_threshold=0.1,
        nms_threshold=0.5,
    )

    assert detections["boxes"].shape == (1, 4)
    assert torch.allclose(
        detections["boxes"][0],
        torch.tensor([0.0, 0.0, 10.0, 10.0]),
    )
    assert torch.equal(detections["labels"], torch.tensor([9]))


def test_postprocess_detections_keeps_different_classes():
    proposals = torch.tensor([
        [0.0, 0.0, 10.0, 10.0],
    ])
    class_logits = torch.zeros(1, 21)
    class_logits[0, 9] = 5.0
    class_logits[0, 13] = 4.0
    box_regression = torch.zeros(1, 84)

    detections = postprocess_detections(
        proposals,
        class_logits,
        box_regression,
        image_size=(100, 100),
        score_threshold=0.1,
        nms_threshold=0.5,
    )

    assert torch.equal(
        detections["labels"],
        torch.tensor([9, 13]),
    )
