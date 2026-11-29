from detection.sentinel.detection_evaluators.base_detection_evaluator import (
    BaseDetectionEvaluator,
)
import time
from collections.abc import Callable
from pathlib import Path

import cv2

from detection.sentinel.frame_processor import FrameProcessor


class VideoInferenceEngine:
    max_processed_fps: int
    max_process_time_per_frame_seconds: int
    frame_processor: FrameProcessor
    detection_evaluators: list[BaseDetectionEvaluator]
    on_exception: Callable[[Exception], None]

    def __init__(
        self,
        max_processed_fps: int,
        frame_processor: FrameProcessor,
        detection_evaluators: list[BaseDetectionEvaluator],
        on_exception: Callable[[Exception], None],
    ):
        self.max_processed_fps = max_processed_fps
        self.max_process_time_per_frame_seconds = 1 / max_processed_fps
        self.frame_processor = frame_processor
        self.detection_evaluators = detection_evaluators
        self.on_exception = on_exception

    def infer(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
    ):
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)

        output_dir.mkdir(exist_ok=True)

        file_paths = []

        for extension in ["mp4", "avi", "mov", "mkv"]:
            file_paths.extend(input_dir.glob(f"*.{extension}"))

        for file_path in file_paths:
            for evaluator in self.detection_evaluators:
                try:
                    video_capture = cv2.VideoCapture(file_path)

                    evaluator.disable_reaction()

                    output_file_dir = output_dir / evaluator.name
                    output_file_path = output_file_dir / file_path.name

                    output_file_dir.mkdir(exist_ok=True, parents=True)

                    fourcc = cv2.VideoWriter.fourcc("X", "V", "I", "D")

                    video_writer = cv2.VideoWriter(
                        str(output_file_path),
                        fourcc,
                        self.max_processed_fps,
                        (
                            int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                            int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                        ),
                    )

                    while video_capture.isOpened():
                        success, frame = video_capture.read()

                        if not success:
                            break

                        detections = self.frame_processor.process_image(frame)
                        frame = evaluator.assimilate(frame, detections)

                        video_writer.write(frame)

                    video_writer.release()

                    print(f"Vídeo processado: {output_file_path}")

                except Exception as exception:
                    self.on_exception(exception)
                finally:
                    evaluator.reset()
                    video_capture.release()
