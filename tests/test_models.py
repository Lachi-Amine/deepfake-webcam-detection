import torch

from deepfake_detection.config import ModelConfig
from deepfake_detection.models import FrameClassifier, TemporalClassifier


def test_tiny_frame_forward():
    config = ModelConfig(kind="tiny", pretrained=False)
    model = FrameClassifier(3, config)
    assert model(torch.randn(2, 3, 64, 64)).shape == (2, 3)


def test_tiny_temporal_forward():
    config = ModelConfig(
        kind="tiny", pretrained=False, hidden_size=16, lstm_layers=1, bidirectional=False
    )
    model = TemporalClassifier(3, config)
    assert model(torch.randn(2, 4, 3, 64, 64)).shape == (2, 3)

