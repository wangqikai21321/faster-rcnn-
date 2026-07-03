import argparse
import os
import sys
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Rectangle

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from faster_rcnn.config import (
    DATA_ROOT,
    DETECTION_CHECKPOINT,
    DETECTION_IMAGE_INDEX,
    DETECTION_OUTPUT,
    DETECTION_PER_IMAGE,
    DETECTION_SCORE_THRESHOLD,
)
from faster_rcnn.data import IMAGENET_MEAN, IMAGENET_STD, VOCDataset, VOC_IDX_TO_CLASS
from faster_rcnn.model import FasterRCNN
from faster_rcnn.roi_heads import postprocess_detections


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DATA_ROOT,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DETECTION_CHECKPOINT,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DETECTION_OUTPUT,
    )
    parser.add_argument("--image-index", type=int, default=DETECTION_IMAGE_INDEX)
    parser.add_argument("--score-threshold", type=float, default=DETECTION_SCORE_THRESHOLD)
    parser.add_argument("--detections-per-image", type=int, default=DETECTION_PER_IMAGE)
    return parser.parse_args()


def draw_box(ax, box, text, edgecolor):
    """Draw one xyxy box on a matplotlib axis."""
    xmin, ymin, xmax, ymax = box.tolist()
    rect = Rectangle(
        (xmin, ymin),
        xmax - xmin,
        ymax - ymin,
        linewidth=2,
        edgecolor=edgecolor,
        facecolor="none",
    )
    ax.add_patch(rect)
    ax.text(
        xmin,
        ymin,
        text,
        color="white",
        fontsize=8,
        bbox={"facecolor": edgecolor, "alpha": 0.8, "pad": 2},
    )


def image_for_visualization(image):
    """Convert a normalized CHW tensor back to displayable HWC RGB."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=image.dtype, device=image.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=image.dtype, device=image.device).view(3, 1, 1)
    image = image * std + mean
    image = image.clamp(0.0, 1.0)
    return image.permute(1, 2, 0).cpu().numpy()


def save_detection_visualization(
    model,
    dataset,
    output_path,
    image_index=0,
    score_threshold=0.02,
    detections_per_image=20,
):
    """Save a visualization image with GT boxes and predicted detections."""
    image, target = dataset[image_index]

    model.eval()
    with torch.no_grad():
        out = model(image.unsqueeze(0))

    detections = postprocess_detections(
        out["proposals"],
        out["class_logits"],
        out["box_regression"],
        image_size=(image.shape[1], image.shape[2]),
        score_threshold=score_threshold,
        detections_per_image=detections_per_image,
    )

    image_for_show = image_for_visualization(image)
    fig, ax = plt.subplots(1, figsize=(8, 6))
    ax.imshow(image_for_show)

    for box, label in zip(target["boxes"], target["labels"]):
        class_name = VOC_IDX_TO_CLASS[int(label)]
        draw_box(ax, box, f"GT {class_name}", edgecolor="lime")

    for box, score, label in zip(
        detections["boxes"],
        detections["scores"],
        detections["labels"],
    ):
        class_name = VOC_IDX_TO_CLASS[int(label)]
        draw_box(ax, box, f"{class_name} {float(score):.2f}", edgecolor="red")

    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return detections


def main():
    args = parse_args()

    dataset = VOCDataset(args.data_root)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    model = FasterRCNN()
    model.load_state_dict(checkpoint["model_state_dict"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    detections = save_detection_visualization(
        model=model,
        dataset=dataset,
        output_path=args.output,
        image_index=args.image_index,
        score_threshold=args.score_threshold,
        detections_per_image=args.detections_per_image,
    )

    print("loaded checkpoint:", args.checkpoint)
    print("saved detections:", args.output)
    print("num detections:", int(detections["boxes"].shape[0]))
    print("top detection scores:", detections["scores"][:5])
    print("top detection labels:", detections["labels"][:5])


if __name__ == "__main__":
    main()
