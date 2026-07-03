import argparse
import os
import sys
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from faster_rcnn.config import DATA_ROOT, DETECTION_CHECKPOINT
from faster_rcnn.data import VOC_CLASSES, VOCDataset
from faster_rcnn.model import FasterRCNN
from faster_rcnn.roi_heads import postprocess_detections
from faster_rcnn.utils.boxes import box_iou


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DETECTION_CHECKPOINT)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--score-threshold", type=float, default=0.05)
    parser.add_argument("--detections-per-image", type=int, default=100)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    return parser.parse_args()


def voc07_ap(recalls, precisions):
    """Compute VOC07 11-point AP."""
    ap = 0.0
    for threshold in torch.arange(0.0, 1.1, 0.1):
        if torch.any(recalls >= threshold):
            precision = torch.max(precisions[recalls >= threshold])
        else:
            precision = torch.tensor(0.0)
        ap += float(precision) / 11.0
    return ap


def collect_ground_truth(target):
    """Collect non-difficult GT boxes by class for one image."""
    gt_by_class = {}
    boxes = target["boxes"]
    labels = target["labels"]
    difficult = target.get("difficult")

    for index, label in enumerate(labels):
        if difficult is not None and int(difficult[index]) == 1:
            continue
        class_id = int(label)
        gt_by_class.setdefault(class_id, []).append(boxes[index])

    return {
        class_id: torch.stack(class_boxes)
        for class_id, class_boxes in gt_by_class.items()
    }


def evaluate_class(detections, ground_truths, class_id, iou_threshold=0.5):
    """Evaluate one class and return AP plus precision/recall tensors."""
    class_detections = [
        detection
        for detection in detections
        if int(detection["label"]) == class_id
    ]
    class_detections.sort(key=lambda detection: float(detection["score"]), reverse=True)

    class_ground_truths = ground_truths.get(class_id, {})
    num_gt = sum(info["boxes"].shape[0] for info in class_ground_truths.values())

    if num_gt == 0:
        return {
            "ap": None,
            "recalls": torch.zeros(0),
            "precisions": torch.zeros(0),
            "num_gt": 0,
            "num_detections": len(class_detections),
        }

    detected = {
        image_id: torch.zeros(info["boxes"].shape[0], dtype=torch.bool)
        for image_id, info in class_ground_truths.items()
    }

    true_positives = torch.zeros(len(class_detections))
    false_positives = torch.zeros(len(class_detections))

    for det_index, detection in enumerate(class_detections):
        image_id = detection["image_id"]
        if image_id not in class_ground_truths:
            false_positives[det_index] = 1
            continue

        gt_boxes = class_ground_truths[image_id]["boxes"]
        pred_box = detection["box"].unsqueeze(0)
        ious = box_iou(pred_box, gt_boxes).squeeze(0)
        max_iou, matched_index = ious.max(dim=0)

        if max_iou >= iou_threshold and not detected[image_id][matched_index]:
            true_positives[det_index] = 1
            detected[image_id][matched_index] = True
        else:
            false_positives[det_index] = 1

    cumulative_tp = torch.cumsum(true_positives, dim=0)
    cumulative_fp = torch.cumsum(false_positives, dim=0)
    recalls = cumulative_tp / num_gt
    precisions = cumulative_tp / torch.clamp(cumulative_tp + cumulative_fp, min=1e-6)
    ap = voc07_ap(recalls, precisions)

    return {
        "ap": ap,
        "recalls": recalls,
        "precisions": precisions,
        "num_gt": num_gt,
        "num_detections": len(class_detections),
    }


def evaluate_map(detections, ground_truths, iou_threshold=0.5):
    class_results = {}
    aps = []

    for class_id in range(1, len(VOC_CLASSES) + 1):
        result = evaluate_class(
            detections,
            ground_truths,
            class_id,
            iou_threshold=iou_threshold,
        )
        class_results[class_id] = result
        if result["ap"] is not None:
            aps.append(result["ap"])

    map_value = sum(aps) / len(aps) if aps else 0.0
    return map_value, class_results


def run_model_on_dataset(
    model,
    dataset,
    device,
    max_images=None,
    score_threshold=0.05,
    detections_per_image=100,
):
    model.eval()
    detections = []
    ground_truths = {}

    num_images = len(dataset) if max_images is None else min(len(dataset), max_images)

    with torch.no_grad():
        for index in range(num_images):
            image, target = dataset[index]
            image_id = target["image_id"]

            for class_id, boxes in collect_ground_truth(target).items():
                ground_truths.setdefault(class_id, {})[image_id] = {"boxes": boxes}

            out = model(image.unsqueeze(0).to(device))
            prediction = postprocess_detections(
                out["proposals"].cpu(),
                out["class_logits"].cpu(),
                out["box_regression"].cpu(),
                image_size=(image.shape[1], image.shape[2]),
                score_threshold=score_threshold,
                detections_per_image=detections_per_image,
            )

            for box, score, label in zip(
                prediction["boxes"],
                prediction["scores"],
                prediction["labels"],
            ):
                detections.append(
                    {
                        "image_id": image_id,
                        "box": box,
                        "score": score,
                        "label": label,
                    }
                )

            print(f"evaluated {index + 1}/{num_images}: {image_id}")

    return detections, ground_truths


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = VOCDataset(args.data_root)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)

    model = FasterRCNN().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    detections, ground_truths = run_model_on_dataset(
        model=model,
        dataset=dataset,
        device=device,
        max_images=args.max_images,
        score_threshold=args.score_threshold,
        detections_per_image=args.detections_per_image,
    )
    map_value, class_results = evaluate_map(
        detections,
        ground_truths,
        iou_threshold=args.iou_threshold,
    )

    for class_id, class_name in enumerate(VOC_CLASSES, start=1):
        ap = class_results[class_id]["ap"]
        if ap is None:
            continue
        print(f"{class_name}: AP={ap:.4f}")

    print(f"mAP@{args.iou_threshold:.2f}: {map_value:.4f}")


if __name__ == "__main__":
    main()
