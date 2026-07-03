import torch


def box_area(boxes):
    """璁＄畻 xyxy 鏍煎紡 boxes 鐨勯潰绉€?
    boxes: [N, 4]
    return: [N]
    """
    widths = boxes[:, 2] - boxes[:, 0]
    heights = boxes[:, 3] - boxes[:, 1]
    return widths * heights


def box_iou(boxes1, boxes2):
    """璁＄畻涓ょ粍 boxes 鐨勪袱涓?IoU銆?
    boxes1: [N, 4]
    boxes2: [M, 4]
    return: [N, M]
    """
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    left_top = torch.maximum(boxes1[:, None, :2], boxes2[:, :2])
    right_bottom = torch.minimum(boxes1[:, None, 2:], boxes2[:, 2:])

    wh = (right_bottom - left_top).clamp(min=0)
    intersection = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2 - intersection

    return intersection / union


def encode_boxes(reference_boxes, target_boxes):
    """鎶?target boxes 缂栫爜鎴愮浉瀵?reference boxes 鐨勫亸绉婚噺銆?
    reference_boxes: [N, 4]锛屽彲浠ユ槸 anchors 鎴?proposals
    target_boxes: [N, 4]锛岄€氬父鏄尮閰嶅埌鐨?GT boxes
    return: [N, 4]锛屾牸寮忎负 [dx, dy, dw, dh]
    """
    reference_widths = reference_boxes[:, 2] - reference_boxes[:, 0]
    reference_heights = reference_boxes[:, 3] - reference_boxes[:, 1]
    reference_center_x = reference_boxes[:, 0] + 0.5 * reference_widths
    reference_center_y = reference_boxes[:, 1] + 0.5 * reference_heights

    target_widths = target_boxes[:, 2] - target_boxes[:, 0]
    target_heights = target_boxes[:, 3] - target_boxes[:, 1]
    target_center_x = target_boxes[:, 0] + 0.5 * target_widths
    target_center_y = target_boxes[:, 1] + 0.5 * target_heights

    dx = (target_center_x - reference_center_x) / reference_widths
    dy = (target_center_y - reference_center_y) / reference_heights
    dw = torch.log(target_widths / reference_widths)
    dh = torch.log(target_heights / reference_heights)

    return torch.stack([dx, dy, dw, dh], dim=1)


def decode_boxes(reference_boxes, deltas):
    """鎶婇娴嬪亸绉婚噺杩樺師鎴愬浘鍍忓潗鏍囦腑鐨?boxes銆?
    reference_boxes: [N, 4]锛屽彲浠ユ槸 anchors 鎴?proposals
    deltas: [N, 4]锛屾牸寮忎负 [dx, dy, dw, dh]
    return: [N, 4]锛寈yxy 鏍煎紡
    """
    reference_widths = reference_boxes[:, 2] - reference_boxes[:, 0]
    reference_heights = reference_boxes[:, 3] - reference_boxes[:, 1]
    reference_center_x = reference_boxes[:, 0] + 0.5 * reference_widths
    reference_center_y = reference_boxes[:, 1] + 0.5 * reference_heights

    dx = deltas[:, 0]
    dy = deltas[:, 1]
    dw = deltas[:, 2]
    dh = deltas[:, 3]

    pred_center_x = dx * reference_widths + reference_center_x
    pred_center_y = dy * reference_heights + reference_center_y
    pred_widths = torch.exp(dw) * reference_widths
    pred_heights = torch.exp(dh) * reference_heights

    xmin = pred_center_x - 0.5 * pred_widths
    ymin = pred_center_y - 0.5 * pred_heights
    xmax = pred_center_x + 0.5 * pred_widths
    ymax = pred_center_y + 0.5 * pred_heights

    return torch.stack([xmin, ymin, xmax, ymax], dim=1)


def clip_boxes_to_image(boxes, image_size):
    """鎶?boxes 瑁佸壀鍒板浘鍍忚寖鍥村唴銆?
    boxes: [N, 4]
    image_size: (height, width)
    return: [N, 4]
    """
    height, width = image_size

    xmin = boxes[:, 0].clamp(min=0, max=width)
    ymin = boxes[:, 1].clamp(min=0, max=height)
    xmax = boxes[:, 2].clamp(min=0, max=width)
    ymax = boxes[:, 3].clamp(min=0, max=height)

    return torch.stack([xmin, ymin, xmax, ymax], dim=1)
