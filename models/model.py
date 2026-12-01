"""Model definition and preprocessing shared by training, evaluation and inference."""
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch

INPUT_SIZE = 384
ENCODER = "resnet18"
MASK_THRESHOLD = 0.5
WEIGHTS_PATH = Path(__file__).with_name("best.pt")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def build_model(encoder_weights=None):
    return smp.Unet(ENCODER, encoder_weights=encoder_weights, in_channels=3, classes=1)


def load_model(path=WEIGHTS_PATH):
    model = build_model()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def resize_input(image):
    return cv2.resize(image, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)


def to_tensor(images):
    """Stack resized BGR uint8 images into a normalised NCHW batch."""
    batch = (np.stack(images)[..., ::-1].astype(np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(batch.transpose(0, 3, 1, 2), np.float32))


@torch.no_grad()
def predict(model, image):
    """Return the foreground probability map at the size of the input image."""
    probability = torch.sigmoid(model(to_tensor([resize_input(image)])))[0, 0].numpy()
    return cv2.resize(probability, image.shape[1::-1], interpolation=cv2.INTER_LINEAR)
