# Required imports
from collections import deque
import os
from typing import Deque, Optional
import numpy as np
import cv2


# Parameters class include important paths and constants
class Parameters:
    def __init__(
        self,
        classes_path: Optional[str] = None,
        model_path: str = "model/resnet-34_kinetics.onnx",
        video_path: Optional[str] = "test/example1.mp4",
    ):
        if classes_path is None:
            resolved_classes = "model/action_recognition_kinetics.txt"
            if (
                not os.path.exists(resolved_classes)
                and os.path.exists("action_recognition_kinetics.txt")
            ):
                resolved_classes = "action_recognition_kinetics.txt"
        else:
            resolved_classes = classes_path

        with open(resolved_classes, "r", encoding="utf-8") as f:
            self.CLASSES = [line.strip() for line in f if line.strip()]
        self.ACTION_RESNET = model_path
        # self.VIDEO_PATH = None
        self.VIDEO_PATH = video_path
        # SAMPLE_DURATION is maximum deque size
        self.SAMPLE_DURATION = 16
        self.SAMPLE_SIZE = 112


def main(param: Optional[Parameters] = None) -> None:
    # Initialise instance of Class Parameter
    if param is None:
        param = Parameters()

    if (
        isinstance(param.SAMPLE_DURATION, bool)
        or not isinstance(param.SAMPLE_DURATION, int)
        or param.SAMPLE_DURATION < 1
    ):
        raise ValueError("SAMPLE_DURATION must be an integer >= 1")
    if (
        isinstance(param.SAMPLE_SIZE, bool)
        or not isinstance(param.SAMPLE_SIZE, int)
        or param.SAMPLE_SIZE < 1
    ):
        raise ValueError("SAMPLE_SIZE must be an integer >= 1")

    # A Double ended queue to store our frames captured and with time
    # old frames will pop out of the deque
    captures: Deque[np.ndarray] = deque(maxlen=param.SAMPLE_DURATION)

    # load the human activity recognition model
    print("[INFO] loading human activity recognition model...")
    net = cv2.dnn.readNet(model=param.ACTION_RESNET)

    print("[INFO] accessing video stream...")
    # Take video file as input if given else turn on web-cam
    # So, the input should be mp4 file or live web-cam video
    vs = cv2.VideoCapture(param.VIDEO_PATH if param.VIDEO_PATH else 0)

    try:
        if not vs.isOpened():
            print("[ERROR] unable to open video stream - exiting")
            return

        while True:
            # Loop over and read capture from the given video input
            (grabbed, capture) = vs.read()

            # break when no frame is grabbed (or end if the video)
            if not grabbed or capture is None or capture.size == 0:
                print("[INFO] no capture read from stream - exiting")
                break
            if (
                not isinstance(capture, np.ndarray)
                or capture.ndim != 3
                or capture.shape[2] != 3
            ):
                raise ValueError("Captured frame must have shape (H, W, 3)")

            # resize frame and append it to our deque
            capture = cv2.resize(capture, dsize=(550, 400))
            captures.append(capture)

            # Process further only when the deque is filled
            if len(captures) < param.SAMPLE_DURATION:
                continue

            # now that our captures array is filled we can
            # construct our image blob
            # We will use SAMPLE_SIZE as height and width for
            # modifying the captured frame
            imageBlob = cv2.dnn.blobFromImages(
                list(captures),
                1.0,
                (param.SAMPLE_SIZE, param.SAMPLE_SIZE),
                (114.7748, 107.7354, 99.4750),
                swapRB=True,
                crop=True,
            )

            # Manipulate the image blob to make it fit as input
            # for the pre-trained OpenCV's
            # Human Action Recognition Model
            imageBlob = np.transpose(imageBlob, (1, 0, 2, 3))
            imageBlob = np.expand_dims(imageBlob, axis=0)

            # Forward pass through model to make prediction
            net.setInput(imageBlob)
            outputs = net.forward()
            raw_outputs = np.asarray(outputs)
            if raw_outputs.size == 0:
                raise ValueError("Model forward pass returned empty output")
            if (
                not np.issubdtype(raw_outputs.dtype, np.number)
                or np.issubdtype(raw_outputs.dtype, np.complexfloating)
            ):
                raise ValueError("Model forward pass returned non-numeric output")
            outputs_arr = raw_outputs.astype(np.float64, copy=False)
            if outputs_arr.ndim == 1:
                scores = outputs_arr
            elif outputs_arr.ndim == 2:
                if outputs_arr.shape[0] != 1:
                    raise ValueError(
                        "Model forward pass expected batch size 1, "
                        f"got shape {outputs_arr.shape}"
                    )
                scores = outputs_arr[0]
            else:
                raise ValueError(
                    "Model forward pass expected 1D or 2D output, "
                    f"got {outputs_arr.ndim}D"
                )
            if not np.all(np.isfinite(scores)):
                raise ValueError("Model forward pass returned non-finite output")
            # Index the maximum probability
            idx = int(np.argmax(scores))
            label = param.CLASSES[idx] if idx < len(param.CLASSES) else "Unknown"

            # Check if the label indicates "sleeping"
            if "sleeping" in label.lower():
                print("Warning: The person is sleeping!")

            # Show the predicted activity on a copy so buffered frames remain unmodified
            display_frame = capture.copy()
            cv2.rectangle(display_frame, (0, 0), (300, 40), (255, 255, 255), -1)
            cv2.putText(
                display_frame,
                label,
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 0),
                2,
            )

            # Display it on the screen
            cv2.imshow("Human Activity Recognition", display_frame)

            key = cv2.waitKey(1) & 0xFF
            # Press key 'q' to break the loop
            if key == ord("q"):
                break
    finally:
        vs.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()