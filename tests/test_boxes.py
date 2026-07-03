import torch


from faster_rcnn.utils.boxes import box_iou, encode_boxes, decode_boxes, clip_boxes_to_image
def test_box_iou():
    boxes1 = torch.tensor([
        [10.0, 10.0, 30.0, 30.0],
    ])

    boxes2 = torch.tensor([
        [10.0, 10.0, 30.0, 30.0],
        [20.0, 20.0, 40.0, 40.0],
        [40.0, 40.0, 50.0, 50.0],
    ])

    iou = box_iou(boxes1, boxes2)

    expected = torch.tensor([
        [1.0, 1.0 / 7.0, 0.0],
    ])

    assert torch.allclose(iou, expected, atol=1e-4)

def test_encode_decode_boxes_round_trip():
    reference_boxes = torch.tensor([
        [10.0, 10.0, 30.0, 30.0],
        [0.0, 0.0, 100.0, 50.0],
    ])

    target_boxes = torch.tensor([
        [20.0, 20.0, 40.0, 40.0],
        [10.0, 5.0, 80.0, 45.0],
    ])

    deltas = encode_boxes(reference_boxes, target_boxes)
    decoded_boxes = decode_boxes(reference_boxes, deltas)

    assert torch.allclose(decoded_boxes, target_boxes, atol=1e-4)

def test_clip_boxes_to_image():
    boxes = torch.tensor([
        [-10.0, 20.0, 220.0, 130.0],
        [50.0, -5.0, 180.0, 90.0],
    ])

    clipped_boxes = clip_boxes_to_image(boxes, image_size=(100, 200))

    expected = torch.tensor([
        [0.0, 20.0, 200.0, 100.0],
        [50.0, 0.0, 180.0, 90.0],
    ])

    assert torch.allclose(clipped_boxes, expected)
