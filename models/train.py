"""Train the segmentation model on train.txt and keep the checkpoint with the best val IoU.

Usage (from the repository root): python models/train.py
"""
import hashlib
import random
import time
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import yaml

from dataset import load_pair, read_split
from model import (ENCODER, INPUT_SIZE, MASK_THRESHOLD, WEIGHTS_PATH, build_model,
                   resize_input, to_tensor)

CONFIG = {
    "architecture": "Unet",
    "encoder": ENCODER,
    "encoder_weights": "imagenet",
    "input_size": INPUT_SIZE,
    "classes": 1,
    "loss": "bce+dice",
    "optimizer": "adam",
    "learning_rate": 3e-4,
    "batch_size": 8,
    "epochs": 60,
    "max_minutes": 25,
    "brightness_range": 0.2,
    "mask_threshold": MASK_THRESHOLD,
    "seed": 42,
}
HERE = Path(__file__).parent


def load_split(name):
    images, masks = [], []
    for stem in read_split(name):
        image, mask = load_pair(stem)
        images.append(resize_input(image))
        masks.append(cv2.resize(mask, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_NEAREST))
    return images, masks


def augment(image, mask):
    if random.random() < 0.5:
        image, mask = image[:, ::-1], mask[:, ::-1]
    if random.random() < 0.5:
        image, mask = image[::-1], mask[::-1]
    turns = random.randrange(4)
    image, mask = np.rot90(image, turns), np.rot90(mask, turns)
    gain = 1 + random.uniform(-CONFIG["brightness_range"], CONFIG["brightness_range"])
    return np.clip(image * gain, 0, 255).astype(np.uint8), mask


def to_target(masks):
    return torch.from_numpy(np.stack(masks)[:, None].astype(np.float32))


def val_iou(model, images, masks):
    model.eval()
    scores = []
    with torch.no_grad():
        for image, mask in zip(images, masks):
            predicted = torch.sigmoid(model(to_tensor([image])))[0, 0].numpy() > MASK_THRESHOLD
            union = np.logical_or(predicted, mask).sum()
            scores.append(np.logical_and(predicted, mask).sum() / union)
    return float(np.mean(scores))


def main():
    random.seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])
    torch.use_deterministic_algorithms(True)
    (HERE / "config.yaml").write_text(yaml.safe_dump(CONFIG, sort_keys=False))

    train_images, train_masks = load_split("train")
    val_images, val_masks = load_split("val")
    model = build_model(CONFIG["encoder_weights"])
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    bce = torch.nn.BCEWithLogitsLoss()
    dice = smp.losses.DiceLoss(mode="binary")

    best, start = -1.0, time.time()
    with open(HERE / "train_log.txt", "w") as log_file:
        def log(line):
            print(line, flush=True)
            print(line, file=log_file, flush=True)

        log(f"train images: {len(train_images)}, val images: {len(val_images)}, "
            f"torch {torch.__version__}, threads {torch.get_num_threads()}")
        for epoch in range(1, CONFIG["epochs"] + 1):
            model.train()
            order = list(range(len(train_images)))
            random.shuffle(order)
            losses = []
            for first in range(0, len(order), CONFIG["batch_size"]):
                pairs = [augment(train_images[i], train_masks[i])
                         for i in order[first:first + CONFIG["batch_size"]]]
                logits = model(to_tensor([image for image, _ in pairs]))
                target = to_target([mask for _, mask in pairs])
                loss = bce(logits, target) + dice(logits, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            score = val_iou(model, val_images, val_masks)
            minutes = (time.time() - start) / 60
            saved = score > best
            if saved:
                best = score
                torch.save(model.state_dict(), WEIGHTS_PATH)
            log(f"epoch {epoch:02d} loss {np.mean(losses):.4f} val_iou {score:.4f} "
                f"minutes {minutes:.2f}{' saved' if saved else ''}")
            if minutes >= CONFIG["max_minutes"]:
                log(f"stopped: time budget of {CONFIG['max_minutes']} minutes reached")
                break
        log(f"best val IoU: {best:.4f}")

    digest = hashlib.sha256(WEIGHTS_PATH.read_bytes()).hexdigest()
    (HERE / "weights.sha256").write_text(f"{digest}  {WEIGHTS_PATH.name}\n")


if __name__ == "__main__":
    main()
