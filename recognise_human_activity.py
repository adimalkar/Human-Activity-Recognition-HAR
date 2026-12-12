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
        resolved_classes = classes_path or "model/action_recognition_kinetics.txt"
        if (
            classes_path is None
            and not os.path.exists(resolved_classes)
            and os.path.exists("action_recognition_kinetics.txt")
        ):
            resolved_classes = "action_recognition_kinetics.txt"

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
        while True:
            # Loop over and read capture from the given video input
            (grabbed, capture) = vs.read()

            # break when no frame is grabbed (or end if the video)
            if not grabbed:
                print("[INFO] no capture read from stream - exiting")
                break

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
                captures,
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
            # Index the maximum probability
            idx = int(np.argmax(outputs))
            label = param.CLASSES[idx] if idx < len(param.CLASSES) else "Unknown"

            # Check if the label indicates "sleeping"
            if "sleeping" in label.lower():
                print("Warning: The person is sleeping!")

            # Show the predicted activity
            cv2.rectangle(capture, (0, 0), (300, 40), (255, 255, 255), -1)
            cv2.putText(
                capture,
                label,
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 0),
                2,
            )

            # Display it on the screen
            cv2.imshow("Human Activity Recognition", capture)

            key = cv2.waitKey(1) & 0xFF
            # Press key 'q' to break the loop
            if key == ord("q"):
                break
    finally:
        vs.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()