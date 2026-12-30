import importlib
import sys
import types
from pathlib import Path
from typing import Any, Tuple
from unittest.mock import MagicMock

import numpy as np
import pytest


def _make_mock_cv2() -> types.ModuleType:
    """Create a minimal cv2 stub for environments without opencv-python."""
    mock_cv2 = types.ModuleType("cv2")
    mock_cv2.FONT_HERSHEY_SIMPLEX = 0  # type: ignore[attr-defined]

    def resize(frame: np.ndarray, dsize: Tuple[int, int]) -> np.ndarray:
        w, h = dsize
        channels = frame.shape[2] if frame.ndim == 3 else 1
        if frame.ndim == 2:
            return np.zeros((h, w), dtype=frame.dtype)
        return np.zeros((h, w, channels), dtype=frame.dtype)

    def blob_from_images(
        images: Any,
        scalefactor: float = 1.0,
        size: Tuple[int, int] = (112, 112),
        mean: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        swapRB: bool = False,
        crop: bool = False,
    ) -> np.ndarray:
        n = len(images)
        w, h = size
        return np.zeros((n, 3, h, w), dtype=np.float32)

    mock_dnn = types.SimpleNamespace(
        blobFromImages=MagicMock(side_effect=blob_from_images),
        readNet=MagicMock(),
    )
    mock_cv2.resize = MagicMock(side_effect=resize)  # type: ignore[attr-defined]
    mock_cv2.dnn = mock_dnn  # type: ignore[attr-defined]
    mock_cv2.rectangle = MagicMock()  # type: ignore[attr-defined]
    mock_cv2.putText = MagicMock()  # type: ignore[attr-defined]
    mock_cv2.imshow = MagicMock()  # type: ignore[attr-defined]
    mock_cv2.waitKey = MagicMock(return_value=ord("q"))  # type: ignore[attr-defined]
    mock_cv2.destroyAllWindows = MagicMock()  # type: ignore[attr-defined]
    mock_cv2.VideoCapture = MagicMock()  # type: ignore[attr-defined]
    return mock_cv2


@pytest.fixture()
def classifier_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    mock_cv2 = _make_mock_cv2()
    monkeypatch.setitem(sys.modules, "cv2", mock_cv2)
    sys.modules.pop("activity_classifier", None)
    module = importlib.import_module("activity_classifier")
    return module


def test_init_loads_kinetics_classes(classifier_module: Any) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    class_file = str(repo_root / "action_recognition_kinetics.txt")
    clf = classifier_module.ActivityClassifier(class_file=class_file)
    assert len(clf.classes) == 400
    assert clf.classes[0] == "abseiling"


def test_init_missing_class_file_returns_empty_list(
    classifier_module: Any, tmp_path: Path
) -> None:
    clf = classifier_module.ActivityClassifier(
        class_file=str(tmp_path / "does_not_exist.txt")
    )
    assert clf.classes == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sample_duration": 0},
        {"sample_duration": -1},
        {"sample_duration": True},
        {"sample_duration": 1.5},
        {"sample_size": 0},
        {"sample_size": False},
        {"smoothing_frames": 0},
        {"smoothing_frames": True},
        {"confidence_threshold": -0.01},
        {"confidence_threshold": 1.01},
        {"confidence_threshold": float("nan")},
        {"confidence_threshold": True},
    ],
)
def test_init_rejects_invalid_parameters(
    classifier_module: Any, kwargs: dict[str, Any]
) -> None:
    with pytest.raises(ValueError):
        classifier_module.ActivityClassifier(**kwargs)


def test_preprocess_blob_shape_and_calls(classifier_module: Any) -> None:
    clf = classifier_module.ActivityClassifier(
        class_file="missing.txt", sample_duration=4, sample_size=64
    )
    frames = [np.ones((100, 120, 3), dtype=np.uint8) for _ in range(4)]

    blob = clf.preprocess_blob(frames)

    assert blob.shape == (1, 3, 4, 64, 64)
    assert sys.modules["cv2"].resize.call_count == 4
    sys.modules["cv2"].dnn.blobFromImages.assert_called_once()
    _, call_kwargs = sys.modules["cv2"].dnn.blobFromImages.call_args
    assert call_kwargs["size"] == (64, 64)
    assert call_kwargs["swapRB"] is True
    assert call_kwargs["crop"] is False


def test_preprocess_blob_rejects_empty_frames(classifier_module: Any) -> None:
    clf = classifier_module.ActivityClassifier(class_file="missing.txt")
    with pytest.raises(ValueError, match="empty"):
        clf.preprocess_blob([])
    empty_frames: list[np.ndarray] = []
    with pytest.raises(ValueError, match="empty"):
        clf.preprocess_blob(iter(empty_frames))


def test_preprocess_blob_accepts_generator_frames(classifier_module: Any) -> None:
    clf = classifier_module.ActivityClassifier(
        class_file="missing.txt", sample_duration=2, sample_size=32
    )
    gen = (np.ones((20, 20, 3), dtype=np.uint8) for _ in range(2))
    blob = clf.preprocess_blob(gen)
    assert blob.shape == (1, 3, 2, 32, 32)


def test_preprocess_blob_rejects_invalid_frame_element(
    classifier_module: Any,
) -> None:
    clf = classifier_module.ActivityClassifier(class_file="missing.txt")
    with pytest.raises(ValueError, match="non-empty numpy.ndarray"):
        clf.preprocess_blob([np.array([])])


@pytest.mark.parametrize(
    "bad_frame",
    [
        np.ones((10, 10), dtype=np.uint8),
        np.ones((10, 10, 4), dtype=np.uint8),
        np.ones((1, 10, 10, 3), dtype=np.uint8),
    ],
)
def test_preprocess_blob_rejects_non_3_channel_frames(
    classifier_module: Any, bad_frame: np.ndarray
) -> None:
    clf = classifier_module.ActivityClassifier(class_file="missing.txt")
    with pytest.raises(ValueError, match=r"\(H, W, 3\)"):
        clf.preprocess_blob([bad_frame])


@pytest.mark.parametrize(
    "bad_frame",
    [
        np.ones((10, 10, 3), dtype=bool),
        np.ones((10, 10, 3), dtype=np.complex64),
        np.ones((10, 10, 3), dtype=object),
        np.full((10, 10, 3), "a"),
        np.full((10, 10, 3), np.timedelta64(1, "s")),
        np.full((10, 10, 3), np.datetime64("2026-01-01")),
    ],
)
def test_preprocess_blob_rejects_non_numeric_frame_dtypes(
    classifier_module: Any, bad_frame: np.ndarray
) -> None:
    clf = classifier_module.ActivityClassifier(class_file="missing.txt")
    with pytest.raises(ValueError, match="real numeric"):
        clf.preprocess_blob([bad_frame])


def test_preprocess_blob_handles_masked_array_frames(
    classifier_module: Any,
) -> None:
    clf = classifier_module.ActivityClassifier(
        class_file="missing.txt", sample_duration=1, sample_size=32
    )
    masked_frame = np.ma.array(np.ones((10, 10, 3), dtype=np.uint8), mask=True)
    with pytest.raises(ValueError, match="masked"):
        clf.preprocess_blob([masked_frame])

    unmasked_frame = np.ma.array(np.ones((10, 10, 3), dtype=np.uint8), mask=False)
    blob = clf.preprocess_blob([unmasked_frame])
    assert blob.shape == (1, 3, 1, 32, 32)


def test_smooth_prediction_majority_and_tie_breaking(classifier_module: Any) -> None:
    clf = classifier_module.ActivityClassifier(
        class_file="missing.txt", smoothing_frames=4, confidence_threshold=0.5
    )

    assert clf.smooth_prediction("walking", 0.2) == ("UNCERTAIN", 0.2)
    # 1-1 tie resolves to most recent ("running") instead of stale "UNCERTAIN"
    assert clf.smooth_prediction("running", 0.8) == ("running", 0.8)
    assert clf.smooth_prediction("walking", 0.9) == ("walking", 0.9)
    # History is ["UNCERTAIN", "running", "walking", "running"] -> "running" (2)
    assert clf.smooth_prediction("running", 0.7) == ("running", 0.7)


@pytest.mark.parametrize(
    "bad_conf",
    [float("nan"), float("inf"), -0.01, 1.01, True, np.bool_(True), np.float32("nan")],
)
def test_smooth_prediction_rejects_invalid_confidence(
    classifier_module: Any, bad_conf: Any
) -> None:
    clf = classifier_module.ActivityClassifier(class_file="missing.txt")
    with pytest.raises(ValueError, match="confidence"):
        clf.smooth_prediction("walking", bad_conf)


def test_accepts_numpy_real_scalars_and_returns_python_float(
    classifier_module: Any,
) -> None:
    clf = classifier_module.ActivityClassifier(
        class_file="missing.txt",
        smoothing_frames=2,
        confidence_threshold=np.float32(0.4),
    )
    assert type(clf.confidence_threshold) is float
    assert clf.confidence_threshold == pytest.approx(0.4, abs=1e-6)

    label, conf = clf.smooth_prediction("walking", np.float32(0.85))
    assert label == "walking"
    assert type(conf) is float
    assert conf == pytest.approx(0.85, abs=1e-4)

    label2, conf2 = clf.smooth_prediction("running", np.int64(1))
    assert label2 == "running"
    assert type(conf2) is float
    assert conf2 == 1.0

    with pytest.raises(ValueError, match="confidence_threshold"):
        classifier_module.ActivityClassifier(
            class_file="missing.txt", confidence_threshold=np.bool_(True)
        )


def test_accepts_numpy_integer_scalars_for_dimensions(
    classifier_module: Any,
) -> None:
    clf = classifier_module.ActivityClassifier(
        class_file="missing.txt",
        sample_duration=np.int64(4),
        sample_size=np.int32(64),
        smoothing_frames=np.uint8(3),
    )
    assert type(clf.sample_duration) is int
    assert clf.sample_duration == 4
    assert type(clf.sample_size) is int
    assert clf.sample_size == 64
    assert type(clf.smoothing_frames) is int
    assert clf.smoothing_frames == 3

    for bad_bool in (np.bool_(True), np.bool_(False)):
        with pytest.raises(ValueError, match="sample_duration"):
            classifier_module.ActivityClassifier(
                class_file="missing.txt", sample_duration=bad_bool
            )


@pytest.mark.parametrize("huge_int", [10**400, -(10**400)])
def test_rejects_huge_integers_with_value_error_not_overflow(
    classifier_module: Any, huge_int: int
) -> None:
    with pytest.raises(ValueError, match="confidence_threshold"):
        classifier_module.ActivityClassifier(
            class_file="missing.txt", confidence_threshold=huge_int
        )
    clf = classifier_module.ActivityClassifier(class_file="missing.txt")
    with pytest.raises(ValueError, match="confidence"):
        clf.smooth_prediction("walking", huge_int)


def test_format_output_extreme_logits_no_warning(
    classifier_module: Any, tmp_path: Path
) -> None:
    import warnings

    class_file = tmp_path / "classes.txt"
    class_file.write_text("walking\nrunning\n", encoding="utf-8")
    clf = classifier_module.ActivityClassifier(class_file=str(class_file))

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = clf.format_output(np.array([1e308, -1e308]))

    assert out["raw_top_activity"] == "walking"
    assert out["predicted_activity"] == "walking"
    assert out["confidence"] == 1.0
    assert out["is_confident"] is True


def test_format_output_handles_1d_and_2d_probabilities(
    classifier_module: Any, tmp_path: Path
) -> None:
    class_file = tmp_path / "classes.txt"
    class_file.write_text("walking\nrunning\njumping\n", encoding="utf-8")

    clf = classifier_module.ActivityClassifier(
        class_file=str(class_file), smoothing_frames=3, confidence_threshold=0.3
    )

    out_1d = clf.format_output(np.array([0.1, 0.8, 0.1]))
    assert out_1d == {
        "predicted_activity": "running",
        "raw_top_activity": "running",
        "confidence": 0.8,
        "is_confident": True,
    }

    out_2d = clf.format_output(np.array([[0.05, 0.05, 0.9]]))
    assert out_2d["raw_top_activity"] == "jumping"
    assert out_2d["confidence"] == 0.9
    assert out_2d["is_confident"] is True


def test_format_output_applies_stable_softmax_to_raw_logits(
    classifier_module: Any, tmp_path: Path
) -> None:
    class_file = tmp_path / "classes.txt"
    class_file.write_text("walking\nrunning\nsleeping\n", encoding="utf-8")

    clf = classifier_module.ActivityClassifier(
        class_file=str(class_file), smoothing_frames=1, confidence_threshold=0.5
    )

    # All-negative raw logits should normalize into valid probabilities > 0.5
    out_neg = clf.format_output(np.array([[-0.2, -2.5, -3.0]]))
    assert out_neg["raw_top_activity"] == "walking"
    assert out_neg["predicted_activity"] == "walking"
    assert 0.85 < out_neg["confidence"] < 0.90
    assert out_neg["is_confident"] is True

    # Large logits must not overflow exp()
    out_large = clf.format_output(np.array([[1000.0, 1002.0, 999.0]]))
    assert out_large["raw_top_activity"] == "running"
    assert out_large["confidence"] == pytest.approx(0.8438, abs=1e-4)
    assert out_large["is_confident"] is True


def test_format_output_threshold_consistency_with_rounding(
    classifier_module: Any, tmp_path: Path
) -> None:
    class_file = tmp_path / "classes.txt"
    class_file.write_text("walking\nrunning\njumping\n", encoding="utf-8")

    clf = classifier_module.ActivityClassifier(
        class_file=str(class_file), smoothing_frames=1, confidence_threshold=0.30
    )

    # 0.29996 rounds to 0.3000, but is strictly below 0.30 threshold
    out = clf.format_output(np.array([0.29996, 0.25, 0.25, 0.20004]))
    assert out["predicted_activity"] == "UNCERTAIN"
    assert out["is_confident"] is False


def test_format_output_unknown_index_and_invalid_shapes(
    classifier_module: Any,
) -> None:
    clf = classifier_module.ActivityClassifier(class_file="missing.txt")
    out = clf.format_output(np.array([[0.1, 0.9]]))
    assert out["raw_top_activity"] == "Unknown"

    with pytest.raises(ValueError, match="empty"):
        clf.format_output(np.array([]))
    with pytest.raises(ValueError, match="batch size 1"):
        clf.format_output(np.array([[0.5, 0.5], [0.5, 0.5]]))
    with pytest.raises(ValueError, match="1D or 2D"):
        clf.format_output(np.zeros((1, 1, 2)))
    with pytest.raises(ValueError, match="finite"):
        clf.format_output(np.array([[float("nan"), 1.0]]))


@pytest.mark.parametrize(
    "bad_probs",
    [
        np.array([True, False]),
        np.array([1 + 2j, 0 + 0j]),
        np.array(["0.2", "0.8"]),
        np.array([None, None]),
        np.array([np.timedelta64(1, "s"), np.timedelta64(5, "s")]),
        np.array([np.timedelta64("NaT", "s"), np.timedelta64(5, "s")]),
        np.array([np.datetime64("2026-01-01"), np.datetime64("2026-01-02")]),
    ],
)
def test_format_output_rejects_non_real_numeric_dtypes(
    classifier_module: Any, bad_probs: np.ndarray
) -> None:
    clf = classifier_module.ActivityClassifier(class_file="missing.txt")
    with pytest.raises(ValueError, match="real numeric"):
        clf.format_output(bad_probs)


def test_format_output_preserves_argmax_precision(
    classifier_module: Any, tmp_path: Path
) -> None:
    class_file = tmp_path / "classes.txt"
    class_file.write_text("walking\nrunning\n", encoding="utf-8")
    clf = classifier_module.ActivityClassifier(
        class_file=str(class_file), smoothing_frames=1, confidence_threshold=0.5
    )

    # Softmax exp(-1e-17) rounds to 1.0 in float64, so argmax(probs) would flip to 0
    out_close = clf.format_output(np.array([0.0, 1e-17], dtype=np.float64))
    assert out_close["raw_top_activity"] == "running"
    assert out_close["predicted_activity"] == "running"
    assert out_close["confidence"] == 0.5

    # int64 values above 2**53 lose precision when cast to float64
    out_int64 = clf.format_output(np.array([2**63 - 2, 2**63 - 1], dtype=np.int64))
    assert out_int64["raw_top_activity"] == "running"
    assert out_int64["predicted_activity"] == "running"
    assert out_int64["confidence"] == 0.5


@pytest.mark.skipif(
    not hasattr(np, "float128"), reason="float128 not supported on this platform"
)
def test_format_output_rejects_float128_overflow_without_warning(
    classifier_module: Any,
) -> None:
    import warnings

    clf = classifier_module.ActivityClassifier(class_file="missing.txt")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError, match="finite"):
            clf.format_output(
                np.array([np.float128("1e308"), np.float128("1e309")])
            )


def test_format_output_accepts_float32_array(
    classifier_module: Any, tmp_path: Path
) -> None:
    class_file = tmp_path / "classes.txt"
    class_file.write_text("walking\nrunning\n", encoding="utf-8")
    clf = classifier_module.ActivityClassifier(class_file=str(class_file))
    out = clf.format_output(np.array([[0.25, 0.75]], dtype=np.float32))
    assert out["predicted_activity"] == "running"
    assert type(out["confidence"]) is float
    assert out["confidence"] == 0.75


@pytest.mark.parametrize(
    "masked_probs",
    [
        np.ma.array([10.0, 1.0], mask=[True, False]),
        np.ma.array([[10.0, 1.0]], mask=[[True, False]]),
        np.ma.array([0.1, 0.9], mask=[True, True]),
    ],
)
def test_format_output_rejects_masked_arrays(
    classifier_module: Any, masked_probs: np.ndarray
) -> None:
    clf = classifier_module.ActivityClassifier(class_file="missing.txt")
    with pytest.raises(ValueError, match="masked"):
        clf.format_output(masked_probs)


def test_format_output_accepts_unmasked_masked_array(
    classifier_module: Any, tmp_path: Path
) -> None:
    class_file = tmp_path / "classes.txt"
    class_file.write_text("walking\nrunning\n", encoding="utf-8")
    clf = classifier_module.ActivityClassifier(class_file=str(class_file))
    unmasked = np.ma.array([0.2, 0.8], mask=[False, False])
    out = clf.format_output(unmasked)
    assert out["raw_top_activity"] == "running"
    assert out["confidence"] == 0.8
