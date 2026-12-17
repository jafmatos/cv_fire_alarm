from datetime import datetime
from sentinel.metadata_registrator import MetadataRegistrator
import threading
import time
import traceback
from collections.abc import Callable
from typing import Any

import cv2

from sentinel.camera_video_capture import CameraVideoCapture
from sentinel.detection_evaluators.base_detection_evaluator import (
    BaseDetectionEvaluator,
)
from sentinel.frame_processor import Detection, FrameProcessor
from sentinel.logger import Logger
from sentinel.video_stream_buffer import VideoStreamBuffer


class RealTimeMonitoringEngine:
    video_source: Any
    video_capture: CameraVideoCapture = None
    max_processed_fps: int
    max_process_time_per_frame_seconds: int
    frame_processor: FrameProcessor
    detection_evaluators: list[BaseDetectionEvaluator]
    on_detected: Callable[[list[Detection]], None]
    on_not_detected: Callable[[], None]
    on_exception: Callable[[Exception], None] | None
    logger: Logger | None
    stream_buffers: dict[str, VideoStreamBuffer] | None
    metadata_registrator: MetadataRegistrator

    def __init__(
        self,
        video_source: Any,
        max_processed_fps: int,
        frame_processor: FrameProcessor,
        detection_evaluators: list[BaseDetectionEvaluator],
        metadata_registrator: MetadataRegistrator,
        on_exception: Callable[[Exception], None] | None = None,
        logger: Logger | None = None,
        stream_buffers: dict[str, VideoStreamBuffer] | None = None,
    ):
        self.video_source = video_source
        self.max_processed_fps = max_processed_fps
        self.max_process_time_per_frame_seconds = 1 / max_processed_fps
        self.frame_processor = frame_processor
        self.detection_evaluators = detection_evaluators
        self.metadata_registrator = metadata_registrator
        self.logger = logger
        self.stream_buffers = stream_buffers
        self.on_exception = on_exception

    def monitor(
        self,
        is_stopped_event: threading.Event,
        is_running_event: threading.Event,
        is_retrying_event: threading.Event,
        retry_count: int = -1,
        retry_interval_seconds: int = 0,
    ):
        retries = 0

        while not is_stopped_event.is_set():
            try:
                if retries > retry_count >= 0:
                    if self.logger is not None: self.logger.warn(
                        "Número máximo de tentativas atingido. Interrompendo o monitoramento."
                    )

                    is_retrying_event.clear()
                    is_running_event.clear()
                    is_stopped_event.set()

                    break

                elif retries > 0 and self.logger is not None:
                    self.logger.info(f"Tentativa n° {retries}")

                    if not is_retrying_event.is_set(): is_retrying_event.set()

                self.video_capture = CameraVideoCapture(video_source=self.video_source)


                while self.video_capture.is_connected and not is_stopped_event.is_set():
                    process_time_start = time.perf_counter()
                    frame = self.video_capture.read_latest()

                    if self.metadata_registrator.get_frame_width() is None: self.metadata_registrator.register_frame_width(frame.shape[1])
                    if self.metadata_registrator.get_frame_height() is None: self.metadata_registrator.register_frame_height(frame.shape[0])


                    detections = self.frame_processor.process(frame)

                    for evaluator in self.detection_evaluators:
                        annot_frame = evaluator.assimilate(frame.copy(), detections)

                        if (
                            self.stream_buffers is not None
                            and evaluator.name in self.stream_buffers
                        ):
                            self.stream_buffers[evaluator.name].publish(annot_frame)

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

                    is_detected = any(evaluator.is_object_currently_detected for evaluator in self.detection_evaluators)

                    self.metadata_registrator.register_frame_process_time(total_process_time_seconds)
                    self.metadata_registrator.register_is_detected(is_detected)
                    
                    if not is_running_event.is_set():
                        is_running_event.set()
                        is_retrying_event.clear()

                    if exceeding_time_seconds > 0:
                        time.sleep(exceeding_time_seconds)

            except Exception as exception:
                if self.logger is not None: self.logger.error(traceback.format_exc())
                if self.on_exception is not None: self.on_exception(exception)
             
                if retries < retry_count or retry_count < 0:
                    is_retrying_event.set()
                    is_running_event.clear()

                    if self.logger is not None: self.logger.info(f"Tentando novamente em {retry_interval_seconds}s...")

                    time.sleep(retry_interval_seconds)

                retries += 1

            finally:
                self.video_capture and self.video_capture.release()

                cv2.destroyAllWindows()

                if is_stopped_event.is_set():
                    is_retrying_event.clear()
                    is_running_event.clear()

