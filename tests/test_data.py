import torch
from PIL import Image

from faster_rcnn.data import (
    compute_resize_size,
    image_to_normalized_tensor,
    resize_image_and_target,
)


def test_compute_resize_size_respects_min_and_max():
    new_height, new_width, scale = compute_resize_size(
        height=375,
        width=500,
        min_size=600,
        max_size=1000,
    )

    assert (new_height, new_width) == (600, 800)
    assert scale == 1.6


def test_resize_image_and_target_scales_boxes():
    image = Image.new("RGB", (500, 375))
    target = {
        "boxes": torch.tensor([[10.0, 20.0, 30.0, 40.0]]),
        "image_size": torch.tensor([375, 500]),
    }

    resized_image, resized_target = resize_image_and_target(
        image,
        target,
        min_size=600,
        max_size=1000,
    )

    assert resized_image.size == (800, 600)
    assert torch.allclose(
        resized_target["boxes"],
        torch.tensor([[16.0, 32.0, 48.0, 64.0]]),
    )
    assert torch.equal(resized_target["image_size"], torch.tensor([600, 800]))


def test_image_to_normalized_tensor_shape_and_dtype():
    image = Image.new("RGB", (20, 10))

    tensor = image_to_normalized_tensor(image)

    assert tensor.shape == (3, 10, 20)
    assert tensor.dtype == torch.float32
