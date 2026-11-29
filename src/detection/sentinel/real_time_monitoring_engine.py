import time
from collections.abc import Callable
from typing import Any

import cv2

from detection.sentinel.annotators.base_annotator import BaseAnnotator
from detection.sentinel.camera_video_capture import CameraVideoCapture
from detection.sentinel.detection_evaluators.base_detection_evaluator import (
    BaseDetectionEvaluator,
)
from detection.sentinel.frame_processor import Detection, FrameProcessor
from detection.sentinel.logger import logger


class RealTimeMonitoringEngine:
    video_source: Any
    video_capture: CameraVideoCapture = None
    max_processed_fps: int
    max_process_time_per_frame_seconds: int
    frame_processor: FrameProcessor
    detection_evaluators: list[BaseDetectionEvaluator]
    on_detected: Callable[[list[Detection]], None]
    on_not_detected: Callable[[], None]
    on_exception: Callable[[Exception], None]

    def __init__(
        self,
        video_source: Any,
        max_processed_fps: int,
        frame_processor: FrameProcessor,
        detection_evaluators: list[BaseDetectionEvaluator],
        on_exception: Callable[[Exception], None],
    ):
        self.video_source = video_source
        self.max_processed_fps = max_processed_fps
        self.max_process_time_per_frame_seconds = 1 / max_processed_fps
        self.frame_processor = frame_processor
        self.detection_evaluators = detection_evaluators
        self.on_exception = on_exception

    def monitor(
        self,
        retry_count: int = -1,
        retry_interval_seconds: int = 0,
    ):
        retries = 0

        while True:
            try:
                self.video_capture = CameraVideoCapture(video_source=self.video_source)

                if retries > retry_count >= 0:
                    logger.warn(
                        "Número máximo de tentativas atingido. Interrompendo o monitoramento."
                    )

                    break

                elif retries > 0:
                    logger.info(f"Tentativa n° {retries}")

                while self.video_capture.is_connected:
                    process_time_start = time.perf_counter()
                    frame = self.video_capture.read_latest()

                    detections = self.frame_processor.process_image(frame)

                    for evaluator in self.detection_evaluators:
                        annot_frame = evaluator.assimilate(frame.copy(), detections)

                        if evaluator.show:
                            cv2.imshow(evaluator.name, annot_frame)

                            if cv2.waitKey(1) & 0xFF == ord("q"):
                                break

                    process_time_end = time.perf_counter()
                    total_process_time_seconds = process_time_end - process_time_start
                    exceeding_time_seconds = (
                        self.max_process_time_per_frame_seconds
                        - total_process_time_seconds
                    )

                    if exceeding_time_seconds > 0:
                        time.sleep(exceeding_time_seconds)

            except Exception as exception:
                self.on_exception(exception)

            finally:
                self.video_capture and self.video_capture.release()

                cv2.destroyAllWindows()

                if retries < retry_count or retry_count < 0:
                    logger.info(f"Tentando novamente em {retry_interval_seconds}s...")

                    time.sleep(retry_interval_seconds)

                retries += 1
