import importlib
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest


def _install_mock_cv2(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    mock_cv2 = types.ModuleType("cv2")
    mock_cv2.FONT_HERSHEY_SIMPLEX = 0  # type: ignore[attr-defined]
    mock_cv2.resize = MagicMock(  # type: ignore[attr-defined]
        side_effect=lambda frame, dsize: np.zeros(
            (dsize[1], dsize[0], 3), dtype=np.uint8
        )
    )
    mock_cv2.dnn = types.SimpleNamespace(  # type: ignore[attr-defined]
        blobFromImages=MagicMock(
            side_effect=lambda imgs, *args, **kwargs: np.zeros(
                (len(imgs), 3, 112, 112), dtype=np.float32
            )
        ),
        readNet=MagicMock(),
    )
    mock_cv2.rectangle = MagicMock()  # type: ignore[attr-defined]
    mock_cv2.putText = MagicMock()  # type: ignore[attr-defined]
    mock_cv2.imshow = MagicMock()  # type: ignore[attr-defined]
    mock_cv2.waitKey = MagicMock(return_value=0)  # type: ignore[attr-defined]
    mock_cv2.destroyAllWindows = MagicMock()  # type: ignore[attr-defined]
    mock_cv2.VideoCapture = MagicMock()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cv2", mock_cv2)
    return mock_cv2


def test_import_has_no_side_effects(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_cv2 = _install_mock_cv2(monkeypatch)
    sys.modules.pop("recognise_human_activity", None)

    module = importlib.import_module("recognise_human_activity")

    assert hasattr(module, "Parameters")
    assert hasattr(module, "main")
    mock_cv2.dnn.readNet.assert_not_called()
    mock_cv2.VideoCapture.assert_not_called()


def test_parameters_loads_classes_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_mock_cv2(monkeypatch)
    sys.modules.pop("recognise_human_activity", None)
    module = importlib.import_module("recognise_human_activity")

    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\nsleeping\n\nrunning\n", encoding="utf-8")

    param = module.Parameters(
        classes_path=str(classes_file),
        model_path="model.onnx",
        video_path="clip.mp4",
    )
    assert param.CLASSES == ["walking", "sleeping", "running"]
    assert param.ACTION_RESNET == "model.onnx"
    assert param.VIDEO_PATH == "clip.mp4"


def test_main_processes_single_display_per_prediction_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mock_cv2 = _install_mock_cv2(monkeypatch)
    sys.modules.pop("recognise_human_activity", None)
    module = importlib.import_module("recognise_human_activity")

    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\nsleeping\n", encoding="utf-8")

    param = module.Parameters(
        classes_path=str(classes_file),
        model_path="fake.onnx",
        video_path="fake.mp4",
    )
    param.SAMPLE_DURATION = 2

    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    fake_cap = MagicMock()
    fake_cap.read.side_effect = [
        (True, frame),
        (True, frame),
        (False, None),
    ]
    mock_cv2.VideoCapture.return_value = fake_cap

    fake_net = MagicMock()
    fake_net.forward.return_value = np.array([[0.1, 0.9]])
    mock_cv2.dnn.readNet.return_value = fake_net

    module.main(param)

    captured = capsys.readouterr()
    assert "Warning: The person is sleeping!" in captured.out
    # Regression guard: only 1 imshow/putText call per ready frame (no duplicate block)
    assert mock_cv2.imshow.call_count == 1
    assert mock_cv2.putText.call_count == 1
    fake_cap.release.assert_called_once()
    mock_cv2.destroyAllWindows.assert_called_once()


def test_main_does_not_mutate_buffered_frames_with_overlay(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mock_cv2 = _install_mock_cv2(monkeypatch)

    # Preserve input frame marker values across resize and simulate OpenCV in-place draw
    mock_cv2.resize = MagicMock(  # type: ignore[attr-defined]
        side_effect=lambda frame, dsize: np.full(
            (dsize[1], dsize[0], 3), int(frame[0, 0, 0]), dtype=np.uint8
        )
    )

    def mutate_in_place(img: np.ndarray, *args: object, **kwargs: object) -> None:
        img[:40, :300] = 255

    mock_cv2.rectangle = MagicMock(side_effect=mutate_in_place)  # type: ignore[attr-defined]

    seen_batches: list[list[np.ndarray]] = []

    def capture_blob(
        imgs: list[np.ndarray], *args: object, **kwargs: object
    ) -> np.ndarray:
        assert isinstance(imgs, list)
        seen_batches.append([img.copy() for img in imgs])
        return np.zeros((len(imgs), 3, 112, 112), dtype=np.float32)

    mock_cv2.dnn.blobFromImages = MagicMock(side_effect=capture_blob)

    sys.modules.pop("recognise_human_activity", None)
    module = importlib.import_module("recognise_human_activity")

    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\nrunning\n", encoding="utf-8")

    param = module.Parameters(
        classes_path=str(classes_file),
        model_path="fake.onnx",
        video_path="fake.mp4",
    )
    param.SAMPLE_DURATION = 2

    f1 = np.full((10, 10, 3), 11, dtype=np.uint8)
    f2 = np.full((10, 10, 3), 22, dtype=np.uint8)
    f3 = np.full((10, 10, 3), 33, dtype=np.uint8)
    fake_cap = MagicMock()
    fake_cap.read.side_effect = [
        (True, f1),
        (True, f2),
        (True, f3),
        (False, None),
    ]
    mock_cv2.VideoCapture.return_value = fake_cap

    fake_net = MagicMock()
    fake_net.forward.return_value = np.array([[0.8, 0.2]])
    mock_cv2.dnn.readNet.return_value = fake_net

    module.main(param)

    assert len(seen_batches) == 2
    # Second prediction window contains [f2, f3]; f2 must NOT have 255 overlay pixels
    assert np.all(seen_batches[1][0] == 22)
    assert np.all(seen_batches[1][1] == 33)


def test_parameters_empty_classes_path_does_not_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_mock_cv2(monkeypatch)
    sys.modules.pop("recognise_human_activity", None)
    module = importlib.import_module("recognise_human_activity")

    with pytest.raises(OSError):
        module.Parameters(classes_path="")


def test_parameters_default_classes_resolves_from_other_cwd(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_mock_cv2(monkeypatch)
    sys.modules.pop("recognise_human_activity", None)
    module = importlib.import_module("recognise_human_activity")

    monkeypatch.chdir(tmp_path)
    param = module.Parameters()
    assert len(param.CLASSES) == 400
    assert param.CLASSES[0] == "abseiling"


def test_parameters_default_classes_skips_directory_shadow(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_mock_cv2(monkeypatch)
    sys.modules.pop("recognise_human_activity", None)
    module = importlib.import_module("recognise_human_activity")

    (tmp_path / "model" / "action_recognition_kinetics.txt").mkdir(parents=True)
    (tmp_path / "action_recognition_kinetics.txt").mkdir()
    monkeypatch.chdir(tmp_path)

    param = module.Parameters()
    assert len(param.CLASSES) == 400
    assert param.CLASSES[0] == "abseiling"


@pytest.mark.parametrize(
    "attr,bad_value",
    [
        ("SAMPLE_DURATION", 0),
        ("SAMPLE_DURATION", -2),
        ("SAMPLE_DURATION", True),
        ("SAMPLE_DURATION", np.bool_(True)),
        ("SAMPLE_SIZE", 0),
        ("SAMPLE_SIZE", False),
        ("SAMPLE_SIZE", np.bool_(False)),
    ],
)
def test_main_rejects_invalid_sample_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, attr: str, bad_value: object
) -> None:
    _install_mock_cv2(monkeypatch)
    sys.modules.pop("recognise_human_activity", None)
    module = importlib.import_module("recognise_human_activity")

    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\n", encoding="utf-8")
    param = module.Parameters(classes_path=str(classes_file))
    setattr(param, attr, bad_value)

    with pytest.raises(ValueError):
        module.main(param)


def test_main_exits_cleanly_when_stream_fails_to_open(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mock_cv2 = _install_mock_cv2(monkeypatch)
    sys.modules.pop("recognise_human_activity", None)
    module = importlib.import_module("recognise_human_activity")

    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\n", encoding="utf-8")
    param = module.Parameters(classes_path=str(classes_file), video_path=None)

    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = False
    mock_cv2.VideoCapture.return_value = fake_cap

    module.main(param)

    mock_cv2.VideoCapture.assert_called_once_with(0)
    fake_cap.read.assert_not_called()
    fake_cap.release.assert_called_once()
    mock_cv2.destroyAllWindows.assert_called_once()


@pytest.mark.parametrize(
    "bad_output",
    [
        np.array([]),
        np.array([[float("nan"), 1.0]]),
        np.array([[0.1, 0.2], [0.9, 0.3]]),
        np.zeros((1, 1, 2)),
        np.array(0.9),
        np.array([[True, False]]),
        np.array([[1 + 2j, 0 + 0j]]),
        np.array([["0.1", "0.9"]]),
        np.array([[np.timedelta64(1, "s"), np.timedelta64(5, "s")]]),
        np.array([[np.timedelta64("NaT", "s"), np.timedelta64(5, "s")]]),
        np.array([[np.datetime64("2026-01-01"), np.datetime64("2026-01-02")]]),
        np.ma.array([[10.0, 1.0]], mask=[[True, False]]),
        np.ma.array([0.1, 0.9], mask=[True, True]),
    ],
)
def test_main_rejects_invalid_model_outputs_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad_output: np.ndarray
) -> None:
    mock_cv2 = _install_mock_cv2(monkeypatch)
    sys.modules.pop("recognise_human_activity", None)
    module = importlib.import_module("recognise_human_activity")

    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\nrunning\n", encoding="utf-8")
    param = module.Parameters(classes_path=str(classes_file), video_path="clip.mp4")
    param.SAMPLE_DURATION = 1

    fake_cap = MagicMock()
    fake_cap.read.return_value = (True, np.zeros((10, 10, 3), dtype=np.uint8))
    mock_cv2.VideoCapture.return_value = fake_cap

    fake_net = MagicMock()
    fake_net.forward.return_value = bad_output
    mock_cv2.dnn.readNet.return_value = fake_net

    with pytest.raises(ValueError, match="Model forward pass"):
        module.main(param)

    fake_cap.release.assert_called_once()
    mock_cv2.destroyAllWindows.assert_called_once()


def test_main_accepts_1d_model_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mock_cv2 = _install_mock_cv2(monkeypatch)
    sys.modules.pop("recognise_human_activity", None)
    module = importlib.import_module("recognise_human_activity")

    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\nrunning\n", encoding="utf-8")
    param = module.Parameters(classes_path=str(classes_file), video_path="clip.mp4")
    param.SAMPLE_DURATION = 1

    fake_cap = MagicMock()
    fake_cap.read.side_effect = [
        (True, np.zeros((10, 10, 3), dtype=np.uint8)),
        (False, None),
    ]
    mock_cv2.VideoCapture.return_value = fake_cap

    fake_net = MagicMock()
    fake_net.forward.return_value = np.array([0.2, 0.8], dtype=np.float32)
    mock_cv2.dnn.readNet.return_value = fake_net

    module.main(param)

    mock_cv2.putText.assert_called_once()
    assert mock_cv2.putText.call_args.args[1] == "running"


def test_main_preserves_int64_argmax_precision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mock_cv2 = _install_mock_cv2(monkeypatch)
    sys.modules.pop("recognise_human_activity", None)
    module = importlib.import_module("recognise_human_activity")

    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\nrunning\n", encoding="utf-8")
    param = module.Parameters(classes_path=str(classes_file), video_path="clip.mp4")
    param.SAMPLE_DURATION = 1

    fake_cap = MagicMock()
    fake_cap.read.side_effect = [
        (True, np.zeros((10, 10, 3), dtype=np.uint8)),
        (False, None),
    ]
    mock_cv2.VideoCapture.return_value = fake_cap

    fake_net = MagicMock()
    fake_net.forward.return_value = np.array(
        [[2**63 - 2, 2**63 - 1]], dtype=np.int64
    )
    mock_cv2.dnn.readNet.return_value = fake_net

    module.main(param)

    mock_cv2.putText.assert_called_once()
    assert mock_cv2.putText.call_args.args[1] == "running"


def test_main_accepts_numpy_integer_sample_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mock_cv2 = _install_mock_cv2(monkeypatch)
    sys.modules.pop("recognise_human_activity", None)
    module = importlib.import_module("recognise_human_activity")

    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\nrunning\n", encoding="utf-8")
    param = module.Parameters(classes_path=str(classes_file), video_path="clip.mp4")
    param.SAMPLE_DURATION = np.int64(1)  # type: ignore[assignment]
    param.SAMPLE_SIZE = np.int32(64)  # type: ignore[assignment]

    fake_cap = MagicMock()
    fake_cap.read.side_effect = [
        (True, np.zeros((10, 10, 3), dtype=np.uint8)),
        (False, None),
    ]
    mock_cv2.VideoCapture.return_value = fake_cap

    fake_net = MagicMock()
    fake_net.forward.return_value = np.array([[0.2, 0.8]])
    mock_cv2.dnn.readNet.return_value = fake_net

    module.main(param)

    _, blob_args, _ = mock_cv2.dnn.blobFromImages.mock_calls[0]
    assert blob_args[2] == (64, 64)
    assert type(blob_args[2][0]) is int
    mock_cv2.imshow.assert_called_once()


@pytest.mark.parametrize(
    "bad_frame",
    [
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 4), dtype=np.uint8),
        [[1, 2, 3]],
        "frame",
    ],
)
def test_main_rejects_non_3_channel_capture_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad_frame: object
) -> None:
    mock_cv2 = _install_mock_cv2(monkeypatch)
    sys.modules.pop("recognise_human_activity", None)
    module = importlib.import_module("recognise_human_activity")

    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\n", encoding="utf-8")
    param = module.Parameters(classes_path=str(classes_file), video_path="clip.mp4")
    param.SAMPLE_DURATION = 1

    fake_cap = MagicMock()
    fake_cap.read.return_value = (True, bad_frame)
    mock_cv2.VideoCapture.return_value = fake_cap

    with pytest.raises(ValueError, match=r"\(H, W, 3\)"):
        module.main(param)

    fake_cap.release.assert_called_once()
    mock_cv2.destroyAllWindows.assert_called_once()


def test_main_breaks_on_q_key_and_handles_none_frame(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mock_cv2 = _install_mock_cv2(monkeypatch)
    mock_cv2.waitKey = MagicMock(return_value=ord("q"))  # type: ignore[attr-defined]
    sys.modules.pop("recognise_human_activity", None)
    module = importlib.import_module("recognise_human_activity")

    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\n", encoding="utf-8")
    param = module.Parameters(classes_path=str(classes_file), video_path="clip.mp4")
    param.SAMPLE_DURATION = 1

    fake_cap = MagicMock()
    fake_cap.read.side_effect = [
        (True, np.zeros((10, 10, 3), dtype=np.uint8)),
        (True, np.zeros((10, 10, 3), dtype=np.uint8)),
    ]
    mock_cv2.VideoCapture.return_value = fake_cap

    fake_net = MagicMock()
    fake_net.forward.return_value = np.array([[0.9]])
    mock_cv2.dnn.readNet.return_value = fake_net

    module.main(param)
    assert mock_cv2.imshow.call_count == 1

    # Also verify (True, None) and empty arrays break cleanly without crashing resize
    for empty_frame in (None, np.array([]), np.zeros((0, 10, 3), dtype=np.uint8)):
        fake_cap.read.side_effect = [(True, empty_frame)]
        module.main(param)
    assert fake_cap.release.call_count == 4


def test_main_accepts_unmasked_masked_array_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mock_cv2 = _install_mock_cv2(monkeypatch)
    sys.modules.pop("recognise_human_activity", None)
    module = importlib.import_module("recognise_human_activity")

    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\nrunning\n", encoding="utf-8")
    param = module.Parameters(classes_path=str(classes_file), video_path="clip.mp4")
    param.SAMPLE_DURATION = 1

    fake_cap = MagicMock()
    fake_cap.read.side_effect = [
        (True, np.zeros((10, 10, 3), dtype=np.uint8)),
        (False, None),
    ]
    mock_cv2.VideoCapture.return_value = fake_cap

    fake_net = MagicMock()
    fake_net.forward.return_value = np.ma.array([[0.2, 0.8]], mask=[[False, False]])
    mock_cv2.dnn.readNet.return_value = fake_net

    module.main(param)

    mock_cv2.putText.assert_called_once()
    assert mock_cv2.putText.call_args.args[1] == "running"


@pytest.mark.parametrize(
    "bad_frame",
    [
        np.zeros((10, 10, 3), dtype=bool),
        np.zeros((10, 10, 3), dtype=np.complex64),
        np.zeros((10, 10, 3), dtype=object),
        np.full((10, 10, 3), "a"),
        np.full((10, 10, 3), np.timedelta64(1, "s")),
        np.full((10, 10, 3), np.datetime64("2026-01-01")),
    ],
)
def test_main_rejects_non_numeric_capture_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad_frame: np.ndarray
) -> None:
    mock_cv2 = _install_mock_cv2(monkeypatch)
    sys.modules.pop("recognise_human_activity", None)
    module = importlib.import_module("recognise_human_activity")

    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\n", encoding="utf-8")
    param = module.Parameters(classes_path=str(classes_file), video_path="clip.mp4")
    param.SAMPLE_DURATION = 1

    fake_cap = MagicMock()
    fake_cap.read.return_value = (True, bad_frame)
    mock_cv2.VideoCapture.return_value = fake_cap

    with pytest.raises(ValueError, match="real numeric"):
        module.main(param)

    fake_cap.release.assert_called_once()
    mock_cv2.destroyAllWindows.assert_called_once()


def test_main_handles_masked_capture_array_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mock_cv2 = _install_mock_cv2(monkeypatch)
    sys.modules.pop("recognise_human_activity", None)
    module = importlib.import_module("recognise_human_activity")

    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\nrunning\n", encoding="utf-8")
    param = module.Parameters(classes_path=str(classes_file), video_path="clip.mp4")
    param.SAMPLE_DURATION = 1

    fake_cap = MagicMock()
    masked_frame = np.ma.array(np.zeros((10, 10, 3), dtype=np.uint8), mask=True)
    fake_cap.read.return_value = (True, masked_frame)
    mock_cv2.VideoCapture.return_value = fake_cap

    with pytest.raises(ValueError, match="masked"):
        module.main(param)

    fake_cap.release.assert_called_once()
    mock_cv2.destroyAllWindows.assert_called_once()

    unmasked_frame = np.ma.array(np.zeros((10, 10, 3), dtype=np.uint8), mask=False)
    fake_cap.read.side_effect = [(True, unmasked_frame), (False, None)]
    fake_net = MagicMock()
    fake_net.forward.return_value = np.array([[0.2, 0.8]])
    mock_cv2.dnn.readNet.return_value = fake_net

    module.main(param)
    mock_cv2.putText.assert_called_once()
    assert mock_cv2.putText.call_args.args[1] == "running"
