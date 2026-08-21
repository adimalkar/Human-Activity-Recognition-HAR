from collections import deque, Counter
import numpy as np
import cv2
from typing import List, Dict, Any, Optional, Tuple


class ActivityClassifier:
    """
    Video Action Recognition engine utilizing 3D ResNet architectures over Kinetics-400 dataset.
    Implements rolling temporal smoothing to eliminate prediction flicker during live streams.
    """

    def __init__(
        self,
        class_file: str = "action_recognition_kinetics.txt",
        sample_duration: int = 16,
        sample_size: int = 112,
        smoothing_frames: int = 5,
        confidence_threshold: float = 0.30
    ):
        self.sample_duration = sample_duration
        self.sample_size = sample_size
        self.smoothing_frames = smoothing_frames
        self.confidence_threshold = confidence_threshold

        self.classes: List[str] = self._load_classes(class_file)
        self.frame_buffer = deque(maxlen=self.sample_duration)
        self.recent_predictions = deque(maxlen=self.smoothing_frames)

    def _load_classes(self, class_file: str) -> List[str]:
        """Loads class label taxonomy cleanly."""
        try:
            with open(class_file, 'r') as f:
                return [line.strip() for line in f if line.strip()]
        except Exception:
            return []

    def preprocess_blob(self, frames: List[np.ndarray]) -> np.ndarray:
        """
        Constructs a 4D spatial-temporal input blob from buffered frames
        matching (1, 3, sample_duration, sample_size, sample_size) geometry for 3D ResNets.
        """
        resized = [cv2.resize(f, (self.sample_size, self.sample_size)) for f in frames]
        # blobFromImages produces (N, C, H, W)
        blob = cv2.dnn.blobFromImages(
            resized,
            scalefactor=1.0,
            size=(self.sample_size, self.sample_size),
            mean=(114.7748, 107.7354, 99.4750),
            swapRB=True,
            crop=False
        )
        # Reshape to 5D (Batch, Channels, Time, Height, Width)
        blob = np.transpose(blob, (1, 0, 2, 3))
        blob = np.expand_dims(blob, axis=0)
        return blob

    def smooth_prediction(self, top_class: str, confidence: float) -> Tuple[str, float]:
        """Applies majority voting over recent frames to stabilize high-speed video classification."""
        if confidence >= self.confidence_threshold:
            self.recent_predictions.append(top_class)
        else:
            self.recent_predictions.append("UNCERTAIN")

        # Majority vote
        vote_counts = Counter(self.recent_predictions)
        stabilized_class, _ = vote_counts.most_common(1)[0]
        return stabilized_class, round(confidence, 4)

    def format_output(self, raw_probs: np.ndarray) -> Dict[str, Any]:
        """Extracts top predictions, applies softmax probabilities and temporal smoothing."""
        idx = int(np.argmax(raw_probs))
        confidence = float(raw_probs[0][idx])
        top_label = self.classes[idx] if idx < len(self.classes) else "Unknown"

        smoothed_label, conf = self.smooth_prediction(top_label, confidence)

        return {
            "predicted_activity": smoothed_label,
            "raw_top_activity": top_label,
            "confidence": conf,
            "is_confident": conf >= self.confidence_threshold
        }
