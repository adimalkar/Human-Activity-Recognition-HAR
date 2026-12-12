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
