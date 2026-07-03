import torch

from faster_rcnn.rpn import (
    AnchorGenerator,
    RPNHead,
    RegionProposalNetwork,
    flatten_objectness_logits,
    flatten_bbox_deltas,
    compute_rpn_loss,
    generate_proposals,
)

def test_rpn_head_output_shapes():
    head = RPNHead(in_channels=512, num_anchors=9)
    features = torch.randn(2, 512, 24, 32)

    objectness_logits, bbox_deltas = head(features)

    assert objectness_logits.shape == (2, 9, 24, 32)
    assert bbox_deltas.shape == (2, 36, 24, 32)


def test_flatten_rpn_outputs():
    objectness_logits = torch.randn(2, 9, 24, 32)
    bbox_deltas = torch.randn(2, 36, 24, 32)

    flat_objectness = flatten_objectness_logits(objectness_logits)
    flat_bbox_deltas = flatten_bbox_deltas(bbox_deltas, num_anchors=9)

    assert flat_objectness.shape == (2, 6912)
    assert flat_bbox_deltas.shape == (2, 6912, 4)

def test_compute_rpn_loss():
    objectness_logits = torch.zeros(1, 4)
    bbox_deltas = torch.zeros(1, 4, 4)

    labels = torch.tensor([[1, 0, -1, -1]])
    bbox_targets = torch.zeros(1, 4, 4)

    positive_mask = torch.tensor([[True, False, False, False]])
    negative_mask = torch.tensor([[False, True, False, False]])

    objectness_loss, bbox_loss = compute_rpn_loss(
        objectness_logits,
        bbox_deltas,
        labels,
        bbox_targets,
        positive_mask,
        negative_mask,
    )

    assert torch.allclose(objectness_loss, torch.tensor(0.6931), atol=1e-4)
    assert torch.allclose(bbox_loss, torch.tensor(0.0))

def test_generate_proposals_applies_nms():
    anchors = torch.tensor([
        [0.0, 0.0, 10.0, 10.0],
        [1.0, 1.0, 11.0, 11.0],
        [50.0, 50.0, 60.0, 60.0],
    ])
    objectness_logits = torch.tensor([3.0, 2.0, 1.0])
    bbox_deltas = torch.zeros(3, 4)

    proposals, scores = generate_proposals(
        anchors,
        objectness_logits,
        bbox_deltas,
        image_size=(100, 100),
        pre_nms_top_n=3,
        post_nms_top_n=10,
        nms_threshold=0.5,
    )

    expected_proposals = torch.tensor([
        [0.0, 0.0, 10.0, 10.0],
        [50.0, 50.0, 60.0, 60.0],
    ])
    expected_scores = torch.sigmoid(torch.tensor([3.0, 1.0]))

    assert torch.allclose(proposals, expected_proposals)
    assert torch.allclose(scores, expected_scores)


def test_region_proposal_network_forward_without_target():
    rpn = RegionProposalNetwork(
        in_channels=512,
        anchor_generator=AnchorGenerator(),
        post_nms_top_n=50,
    )
    features = torch.randn(1, 512, 23, 31)

    proposals, losses = rpn(
        features,
        image_size=(375, 500),
        target=None,
    )

    assert proposals.shape == (50, 4)
    assert losses == {}


def test_region_proposal_network_forward_with_target():
    rpn = RegionProposalNetwork(
        in_channels=512,
        anchor_generator=AnchorGenerator(),
        post_nms_top_n=50,
    )
    features = torch.randn(1, 512, 23, 31)

    target = {
        "boxes": torch.tensor([
            [100.0, 100.0, 180.0, 180.0],
        ])
    }

    proposals, losses = rpn(
        features,
        image_size=(375, 500),
        target=target,
    )

    assert proposals.shape == (50, 4)
    assert "rpn_objectness_loss" in losses
    assert "rpn_bbox_loss" in losses
    assert losses["rpn_objectness_loss"].ndim == 0
    assert losses["rpn_bbox_loss"].ndim == 0


def test_region_proposal_network_uses_train_and_test_top_n():
    rpn = RegionProposalNetwork(
        in_channels=512,
        anchor_generator=AnchorGenerator(),
        post_nms_top_n_train=40,
        post_nms_top_n_test=10,
    )
    features = torch.randn(1, 512, 23, 31)

    rpn.train()
    train_proposals, _ = rpn(
        features,
        image_size=(375, 500),
        target=None,
    )

    rpn.eval()
    test_proposals, _ = rpn(
        features,
        image_size=(375, 500),
        target=None,
    )

    assert train_proposals.shape == (40, 4)
    assert test_proposals.shape == (10, 4)
