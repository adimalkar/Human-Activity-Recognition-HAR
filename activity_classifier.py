from collections import deque, Counter
import math
import numbers
import numpy as np
import cv2
from typing import List, Dict, Any, Deque, Iterable, Tuple


def _validate_positive_int(value: Any, name: str) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, numbers.Integral)
    ):
        raise ValueError(f"{name} must be an integer >= 1")
    int_value = int(value)
    if int_value < 1:
        raise ValueError(f"{name} must be an integer >= 1")
    return int_value


def _validate_probability(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be finite and between 0.0 and 1.0")
    try:
        prob = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite and between 0.0 and 1.0") from exc
    if not math.isfinite(prob) or not (0.0 <= prob <= 1.0):
        raise ValueError(f"{name} must be finite and between 0.0 and 1.0")
    return prob


class ActivityClassifier:
    """
    Video Action Recognition engine utilizing 3D ResNet architectures over
    Kinetics-400. Implements rolling temporal smoothing to eliminate prediction
    flicker during live streams.
    """

    def __init__(
        self,
        class_file: str = "action_recognition_kinetics.txt",
        sample_duration: int = 16,
        sample_size: int = 112,
        smoothing_frames: int = 5,
        confidence_threshold: float = 0.30
    ):
        self.sample_duration = _validate_positive_int(
            sample_duration, "sample_duration"
        )
        self.sample_size = _validate_positive_int(sample_size, "sample_size")
        self.smoothing_frames = _validate_positive_int(
            smoothing_frames, "smoothing_frames"
        )
        self.confidence_threshold = _validate_probability(
            confidence_threshold, "confidence_threshold"
        )

        self.classes: List[str] = self._load_classes(class_file)
        self.frame_buffer: Deque[np.ndarray] = deque(maxlen=self.sample_duration)
        self.recent_predictions: Deque[str] = deque(maxlen=self.smoothing_frames)

    def _load_classes(self, class_file: str) -> List[str]:
        """Loads class label taxonomy cleanly."""
        try:
            with open(class_file, "r", encoding="utf-8") as f:
                return [line.strip() for line in f if line.strip()]
        except (OSError, UnicodeDecodeError):
            return []

    def preprocess_blob(self, frames: Iterable[np.ndarray]) -> np.ndarray:
        """
        Constructs a 5D spatial-temporal input blob from buffered frames
        matching (1, 3, sample_duration, sample_size, sample_size) geometry
        for 3D ResNets.
        """
        if frames is None:
            raise ValueError("frames must not be empty")
        frame_list = list(frames)
        if not frame_list:
            raise ValueError("frames must not be empty")

        resized = []
        for f in frame_list:
            if f is None or not isinstance(f, np.ndarray) or f.size == 0:
                raise ValueError("Each frame must be a non-empty numpy.ndarray")
            if f.ndim != 3 or f.shape[2] != 3:
                raise ValueError("Each frame must have shape (H, W, 3)")
            if np.ma.is_masked(f):
                raise ValueError("Each frame must not contain masked values")
            if f.dtype.kind not in ("i", "u", "f"):
                raise ValueError("Each frame must contain only real numeric values")
            resized.append(cv2.resize(f, (self.sample_size, self.sample_size)))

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
        """
        Applies majority voting over recent frames to stabilize high-speed
        video classification, breaking ties in favor of the most recent frame.
        """
        prob = _validate_probability(confidence, "confidence")

        if prob >= self.confidence_threshold:
            self.recent_predictions.append(top_class)
        else:
            self.recent_predictions.append("UNCERTAIN")

        # Majority vote; iterate in reverse so ties resolve to the newest prediction
        vote_counts = Counter(reversed(self.recent_predictions))
        stabilized_class, _ = vote_counts.most_common(1)[0]
        return stabilized_class, round(prob, 4)

    def format_output(self, raw_probs: np.ndarray) -> Dict[str, Any]:
        """
        Extracts top predictions, normalizes logits via softmax when needed,
        and applies temporal smoothing.
        """
        if np.ma.is_masked(raw_probs):
            raise ValueError("raw_probs must not contain masked values")
        raw_arr = np.asarray(raw_probs)
        if raw_arr.size == 0:
            raise ValueError("raw_probs must not be empty")
        if raw_arr.dtype.kind not in ("i", "u", "f"):
            raise ValueError("raw_probs must contain only real numeric values")
        if raw_arr.ndim == 1:
            raw_scores = raw_arr
        elif raw_arr.ndim == 2:
            if raw_arr.shape[0] != 1:
                raise ValueError(f"Expected batch size 1, got shape {raw_arr.shape}")
            raw_scores = raw_arr[0]
        else:
            raise ValueError(f"Expected 1D or 2D array, got {raw_arr.ndim}D")

        if not np.all(np.isfinite(raw_scores)):
            raise ValueError("raw_probs must contain only finite values")
        with np.errstate(over="ignore"):
            scores = raw_scores.astype(np.float64, copy=False)
        if not np.all(np.isfinite(scores)):
            raise ValueError("raw_probs must contain only finite values")

        is_prob_dist = bool(
            np.all(scores >= 0.0)
            and np.all(scores <= 1.0)
            and np.isclose(np.sum(scores), 1.0, atol=1e-3)
        )
        if is_prob_dist:
            probs = scores
        else:
            with np.errstate(over="ignore"):
                shifted = scores - np.max(scores)
            exp_scores = np.exp(shifted)
            probs = exp_scores / np.sum(exp_scores)

        idx = int(np.argmax(raw_scores))
        confidence = float(probs[idx])
        top_label = self.classes[idx] if idx < len(self.classes) else "Unknown"
        is_confident = confidence >= self.confidence_threshold

        smoothed_label, conf = self.smooth_prediction(top_label, confidence)

        return {
            "predicted_activity": smoothed_label,
            "raw_top_activity": top_label,
            "confidence": conf,
            "is_confident": is_confident
        }
