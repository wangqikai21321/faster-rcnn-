import torch

from faster_rcnn.backbone import SimpleBackbone, VGGStyleBackbone


def test_simple_backbone_output_shape():
    backbone = SimpleBackbone()

    images = torch.randn(1, 3, 384, 512)
    features = backbone(images)

    assert features.shape == (1, 512, 24, 32)


def test_vgg_style_backbone_output_shape():
    backbone = VGGStyleBackbone()

    images = torch.randn(1, 3, 384, 512)
    features = backbone(images)

    assert features.shape == (1, 512, 24, 32)
