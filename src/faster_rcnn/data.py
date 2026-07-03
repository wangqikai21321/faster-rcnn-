from pathlib import Path
import xml.etree.ElementTree as ET

import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as F


VOC_CLASSES = [
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]

VOC_CLASS_TO_IDX = {class_name: idx + 1 for idx, class_name in enumerate(VOC_CLASSES)}
VOC_IDX_TO_CLASS = {idx + 1: class_name for idx, class_name in enumerate(VOC_CLASSES)}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def parse_voc_xml(annotation_path):
    """解析一份 VOC XML 标注文件。

    boxes 使用 xyxy 格式，类别编号从 1 开始，0 保留给 background。
    """
    annotation_path = Path(annotation_path)
    root = ET.parse(annotation_path).getroot()

    size = root.find("size")
    width = int(size.find("width").text)
    height = int(size.find("height").text)

    labels = []
    boxes = []
    difficult = []

    for obj in root.findall("object"):
        class_name = obj.find("name").text
        label = VOC_CLASS_TO_IDX[class_name]
        labels.append(label)

        difficult_node = obj.find("difficult")
        is_difficult = int(difficult_node.text) if difficult_node is not None else 0
        difficult.append(is_difficult)

        bbox = obj.find("bndbox")
        xmin = float(bbox.find("xmin").text) - 1
        ymin = float(bbox.find("ymin").text) - 1
        xmax = float(bbox.find("xmax").text) - 1
        ymax = float(bbox.find("ymax").text) - 1
        boxes.append([xmin, ymin, xmax, ymax])

    return {
        "image_id": annotation_path.stem,
        "width": width,
        "height": height,
        "original_size": torch.tensor([height, width], dtype=torch.int64),
        "image_size": torch.tensor([height, width], dtype=torch.int64),
        "labels": torch.tensor(labels, dtype=torch.int64),
        "boxes": torch.tensor(boxes, dtype=torch.float32),
        "difficult": torch.tensor(difficult, dtype=torch.int64),
    }


def compute_resize_size(height, width, min_size=600, max_size=1000):
    """按照 Faster R-CNN 常见规则计算 resize 后尺寸。

    短边对齐到 min_size；如果长边超过 max_size，则改用 max_size 限制长边。
    """
    min_original_size = float(min(height, width))
    max_original_size = float(max(height, width))

    scale = min_size / min_original_size
    if max_original_size * scale > max_size:
        scale = max_size / max_original_size

    new_height = int(round(height * scale))
    new_width = int(round(width * scale))
    return new_height, new_width, scale


def resize_image_and_target(image, target, min_size=600, max_size=1000):
    """同步 resize image 和 target boxes。"""
    width, height = image.size
    new_height, new_width, scale = compute_resize_size(
        height,
        width,
        min_size=min_size,
        max_size=max_size,
    )

    image = F.resize(image, [new_height, new_width])

    target = target.copy()
    target["boxes"] = target["boxes"] * scale
    target["image_size"] = torch.tensor([new_height, new_width], dtype=torch.int64)
    target["scale_factor"] = torch.tensor(scale, dtype=torch.float32)

    return image, target


def image_to_normalized_tensor(image):
    """把 PIL image 转成 tensor，并做 ImageNet mean/std normalization。"""
    image = F.to_tensor(image)
    image = F.normalize(image, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    return image


class VOCDataset(Dataset):
    """读取 VOC detection 数据集。"""

    def __init__(
        self,
        root,
        split="trainval",
        resize=True,
        min_size=600,
        max_size=1000,
        normalize=True,
    ):
        self.root = Path(root)
        self.split = split
        self.resize = resize
        self.min_size = min_size
        self.max_size = max_size
        self.normalize = normalize

        split_file = self.root / "ImageSets" / "Main" / f"{split}.txt"
        with split_file.open("r") as f:
            self.image_ids = [x.strip() for x in f.readlines()]

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]

        image_path = self.root / "JPEGImages" / f"{image_id}.jpg"
        annotation_path = self.root / "Annotations" / f"{image_id}.xml"

        image = Image.open(image_path).convert("RGB")
        target = parse_voc_xml(annotation_path)

        if self.resize:
            image, target = resize_image_and_target(
                image,
                target,
                min_size=self.min_size,
                max_size=self.max_size,
            )

        if self.normalize:
            image = image_to_normalized_tensor(image)
        else:
            image = F.to_tensor(image)

        return image, target


def detection_collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)
