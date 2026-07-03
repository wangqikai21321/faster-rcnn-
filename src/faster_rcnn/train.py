import argparse
import os
import random
import sys
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from faster_rcnn.config import (
    DATA_ROOT,
    TRAIN_BATCH_SIZE,
    TRAIN_LR,
    TRAIN_MAX_STEPS_PER_EPOCH,
    TRAIN_MOMENTUM,
    TRAIN_NUM_EPOCHS,
    TRAIN_RUN_DIR,
    TRAIN_SHUFFLE,
)
from faster_rcnn.data import VOCDataset, detection_collate_fn
from faster_rcnn.model import FasterRCNN


def parse_args():
    """解析训练命令行参数。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--run-dir", type=Path, default=TRAIN_RUN_DIR)
    parser.add_argument("--num-epochs", type=int, default=TRAIN_NUM_EPOCHS)
    parser.add_argument(
        "--max-steps-per-epoch",
        type=int,
        default=TRAIN_MAX_STEPS_PER_EPOCH,
    )
    parser.add_argument("--batch-size", type=int, default=TRAIN_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=TRAIN_LR)
    parser.add_argument("--momentum", type=float, default=TRAIN_MOMENTUM)
    parser.add_argument("--shuffle", action="store_true", default=TRAIN_SHUFFLE)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def set_seed(seed):
    """固定随机种子，方便复现实验。"""
    random.seed(seed)
    torch.manual_seed(seed)


def move_target_to_device(target, device):
    """把 target 字典中的 tensor 移动到训练设备。"""
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in target.items()
    }


def train_one_batch(model, images, targets, optimizer, device):
    """训练一个 DataLoader batch。

    DataLoader 返回 list[image] 和 list[target]。
    现在逐图处理的细节已经放进 FasterRCNN.forward 内部，
    训练函数只负责把 batch 交给模型并反向传播总 loss。
    """
    images = [image.to(device) for image in images]
    targets = [move_target_to_device(target, device) for target in targets]

    out = model(images, targets=targets)
    losses = out["losses"]
    total_loss = sum(losses.values())

    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()

    loss_values = {
        key: float(value.detach())
        for key, value in losses.items()
    }
    return total_loss, loss_values


def train_epochs(model, loader, optimizer, num_epochs, device, max_steps_per_epoch=None):
    """按 epoch 训练模型，并记录 step loss 和 epoch 平均 loss。"""
    model.train()
    total_losses = []
    epoch_losses = []

    for epoch in range(num_epochs):
        current_epoch_losses = []
        current_epoch_loss_sums = {
            "rpn_objectness_loss": 0.0,
            "rpn_bbox_loss": 0.0,
            "roi_classification_loss": 0.0,
            "roi_bbox_loss": 0.0,
        }
        num_steps = 0

        for step, (images, targets) in enumerate(loader):
            if max_steps_per_epoch is not None and step >= max_steps_per_epoch:
                break

            total_loss, loss_values = train_one_batch(
                model=model,
                images=images,
                targets=targets,
                optimizer=optimizer,
                device=device,
            )

            loss_value = float(total_loss.detach())
            total_losses.append(loss_value)
            current_epoch_losses.append(loss_value)
            num_steps += 1

            for key in current_epoch_loss_sums:
                current_epoch_loss_sums[key] += loss_values[key]

        if not current_epoch_losses:
            print(f"epoch {epoch + 1:02d} skipped: no training steps")
            continue

        epoch_loss = sum(current_epoch_losses) / len(current_epoch_losses)
        epoch_losses.append(epoch_loss)
        epoch_loss_values = {
            key: value / num_steps
            for key, value in current_epoch_loss_sums.items()
        }

        print(
            f"epoch {epoch + 1:02d}/{num_epochs:02d} | "
            f"steps {num_steps} | "
            f"total {epoch_loss:.4f} | "
            f"rpn_obj {epoch_loss_values['rpn_objectness_loss']:.4f} | "
            f"rpn_box {epoch_loss_values['rpn_bbox_loss']:.4f} | "
            f"roi_cls {epoch_loss_values['roi_classification_loss']:.4f} | "
            f"roi_box {epoch_loss_values['roi_bbox_loss']:.4f}"
        )

    return total_losses, epoch_losses


def save_loss_curve(total_losses, output_path):
    """保存 total loss 曲线。"""
    plt.figure()
    plt.plot(total_losses, marker="o")
    plt.xlabel("step")
    plt.ylabel("total loss")
    plt.title("Training Loss")
    plt.grid(True)
    plt.savefig(output_path)
    plt.close()


def serialize_args(args):
    """把 argparse 参数转成 checkpoint 里容易保存的普通类型。"""
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def save_checkpoint(checkpoint_path, model, optimizer, args, total_losses, epoch_losses):
    """保存模型参数、优化器状态、训练配置和 loss 记录。"""
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "num_epochs": args.num_epochs,
            "max_steps_per_epoch": args.max_steps_per_epoch,
            "args": serialize_args(args),
            "total_losses": total_losses,
            "epoch_losses": epoch_losses,
        },
        checkpoint_path,
    )


def main():
    """训练入口。

    这个文件只负责训练和保存 checkpoint。
    检测结果生成放在 detection.py，mAP 评估放在 evaluate.py。
    """
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("project root:", PROJECT_ROOT)
    print("data root:", args.data_root)
    print("run dir:", args.run_dir)
    print("num epochs:", args.num_epochs)
    print("max steps per epoch:", args.max_steps_per_epoch)
    print("batch size:", args.batch_size)
    print("shuffle:", args.shuffle)
    print("lr:", args.lr)
    print("momentum:", args.momentum)
    print("num workers:", args.num_workers)
    print("seed:", args.seed)
    print("device:", device)

    dataset = VOCDataset(args.data_root)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=args.shuffle,
        num_workers=args.num_workers,
        collate_fn=detection_collate_fn,
    )

    model = FasterRCNN().to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
    )

    print("num images:", len(dataset))
    print(model.__class__.__name__)

    total_losses, epoch_losses = train_epochs(
        model=model,
        loader=loader,
        optimizer=optimizer,
        num_epochs=args.num_epochs,
        device=device,
        max_steps_per_epoch=args.max_steps_per_epoch,
    )

    args.run_dir.mkdir(parents=True, exist_ok=True)
    loss_curve_path = args.run_dir / "loss_curve.png"
    checkpoint_path = args.run_dir / "model.pt"

    save_loss_curve(total_losses, loss_curve_path)
    save_checkpoint(
        checkpoint_path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        args=args,
        total_losses=total_losses,
        epoch_losses=epoch_losses,
    )

    print("saved loss curve:", loss_curve_path)
    print("saved checkpoint:", checkpoint_path)
    print("training ok")


if __name__ == "__main__":
    main()
