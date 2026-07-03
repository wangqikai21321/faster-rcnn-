import torch

from faster_rcnn.rpn import AnchorGenerator


def test_generate_anchors_shape_and_shift():
    generator = AnchorGenerator(stride=16)

    anchors = generator.generate_anchors(feature_height=2, feature_width=3)

    assert anchors.shape == (54, 4)

    first_location_anchors = anchors[:9]
    second_location_anchors = anchors[9:18]

    expected_shift = torch.tensor([16.0, 0.0, 16.0, 0.0])
    assert torch.allclose(second_location_anchors, first_location_anchors + expected_shift)
