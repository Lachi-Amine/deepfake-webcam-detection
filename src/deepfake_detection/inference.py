from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from .data import image_to_tensor
from .preprocessing import FaceDetector
from .training import load_checkpoint, resolve_device


def predict_image(
    checkpoint_path: str,
    image_path: str,
    output_path: str,
    device_name: str | None = None,
) -> list[dict]:
    device = resolve_device(device_name)
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    if checkpoint["mode"] != "frame":
        raise ValueError("predict-image requires a frame checkpoint")
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"cannot read image: {image_path}")
    detector = FaceDetector(fallback_full_frame=True)
    results = []
    for box in detector.detect(image):
        x, y, width, height = box
        face = cv2.resize(image[y : y + height, x : x + width], (224, 224))
        tensor = image_to_tensor(face).unsqueeze(0).to(device)
        with torch.no_grad():
            probabilities = torch.softmax(model(tensor), dim=1).cpu().numpy()[0]
        index = int(np.argmax(probabilities))
        result = {
            "class": checkpoint["classes"][index],
            "confidence": float(probabilities[index]),
            "probabilities": {
                label: float(value)
                for label, value in zip(checkpoint["classes"], probabilities, strict=True)
            },
        }
        results.append(result)
        cv2.rectangle(image, (x, y), (x + width, y + height), (0, 255, 0), 2)
        cv2.putText(
            image,
            f"{result['class']} {result['confidence']:.1%}",
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(output_path, image):
        raise OSError(f"failed to write output image: {output_path}")
    return results

