from sentinel.metadata_registrator import MetadataRegistrator
import threading
from pathlib import Path
from typing import NamedTuple

import onnxruntime as ort
from onnxruntime import InferenceSession

from sentinel.activation_controller import ActivationController
from sentinel.annotators.fire_annotator import FireAnnotator
from sentinel.annotators.smoke_annotator import SmokeAnnotator
from sentinel.detection_evaluators.direct_fire_detection_evaluator import (
    DirectFireDetectionEvaluator,
)
from sentinel.detection_evaluators.spreading_smoke_detection_evaluator import (
    SpreadingSmokeDetectionEvaluator,
)
from sentinel.frame_processor import FrameProcessor
from sentinel.logger import Logger
from sentinel.monitoring_session_parameters import MonitoringSessionParameters
from sentinel.real_time_monitoring_engine import RealTimeMonitoringEngine
from sentinel.recording.incident_recorder import IncidentRecorder, PreRecorder
from sentinel.temporal_filters.linear_regression_temporal_filter import (
    LinearRegressionTemporalFilter,
)
from sentinel.temporal_filters.presence_temporal_filter import (
    PresenceTemporalFilter,
)
from sentinel.tracking.ios_tracker import IOSTracker
from sentinel.value_getters.centroid_y_value_getter import (
    CentroidYValueGetter,
)
from sentinel.value_getters.coverage_value_getter import CoverageValueGetter
from sentinel.video_stream_buffer import VideoStreamBuffer


class MonitoringStatusTuple(NamedTuple):
    RUNNING: str
    STOPPED: str
    RETRYING: str
    READY: str


MONITORING_SESSION_STATUS = MonitoringStatusTuple(
    RUNNING="Ativa",
    STOPPED="Pausada",
    RETRYING="Reiniciando",
    READY="Pronta",
)


class RuntimeMonitoringSession:
    id: str
    model: InferenceSession
    parameters: MonitoringSessionParameters
    start_on_boot: bool
    thread: threading.Thread | None = None
    stream_buffers: dict[str, VideoStreamBuffer]
    _is_retrying_event: threading.Event | None = None
    _is_running_event: threading.Event | None = None
    _is_stopped_event: threading.Event | None = None
    _activation_controller: ActivationController | None = None
    _metadata_registrator: MetadataRegistrator | None = None

    def __init__(
        self, id: str, start_on_boot: bool, parameters: MonitoringSessionParameters
    ):
        self.id = id
        self.start_on_boot = start_on_boot
        self.parameters = parameters
        self.stream_buffers = {
            "fire": VideoStreamBuffer(),
            "smoke": VideoStreamBuffer(),
        }

    def to_dict(self):
        return {"id": self.id, "status": self.status(), "params": dict(self.parameters), "metadata": self._metadata_registrator.to_dict()}

    def _load_model(self, model_path: Path | str) -> InferenceSession:
        self.model = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )

        return self.model

    def _monitor(self):
        extended_logs_dir = Path(self.parameters.LOGS_DIR) / self.id
        extended_incidents_dir = Path(self.parameters.INCIDENTS_DIR) / self.id

        model = self._load_model(self.parameters.ONNX_MODEL_PATH)

        logger = Logger(
            log_dir=extended_logs_dir,
            file_extension=self.parameters.LOGS_FILE_EXTENSION,
            max_days_age=self.parameters.LOGS_MAX_AGE_DAYS,
        )

        self._activation_controller = ActivationController(
            activation_url=self.parameters.ACTIVATION_URL,
            deactivation_url=self.parameters.DEACTIVATION_URL,
            max_workers=self.parameters.THREAD_POOL_EXECUTOR_MAX_WORKERS,
            request_timeout=self.parameters.ACTIVATOR_HTTP_REQUEST_TIMEOUT,
            logger=logger,
        )

        self._metadata_registrator = MetadataRegistrator(
            frame_process_time_deque_length=self.parameters.FRAME_PROCESS_TIME_DEQUE_MAX_LENGTH,
        )

        frame_processor = FrameProcessor(
            session=model,
            image_size=self.parameters.PREPROCESSING_FRAME_SIZE,
            min_confidence=self.parameters.PROCESSING_MINIMUM_CONFIDENCE,
            min_iou=self.parameters.PROCESSING_MINIMUM_NMS_IOU,
            class_names=self.parameters.CLASS_NAMES,
            logger=logger,
        )

        fire_pre_recorder = PreRecorder(
            num_frames=self.parameters.MAX_PROCESSED_FPS
            * self.parameters.INCIDENTS_PRE_RECORD_TIME_SECONDS,
        )

        fire_annotator = FireAnnotator(
            target_class_index=self.parameters.FIRE_CLASS_INDEX
        )

        direct_fire_incident_recorder = IncidentRecorder(
            save_dir=extended_incidents_dir,
            max_days_age=self.parameters.INCIDENTS_MAX_AGE_DAYS,
            max_occurrences=self.parameters.INCIDENTS_MAX_OCCURRENCES,
            frames_per_second=self.parameters.MAX_PROCESSED_FPS,
            frame_width=self.parameters.INCIDENTS_FRAME_WIDTH,
            frame_height=self.parameters.INCIDENTS_FRAME_HEIGHT,
            file_extension=self.parameters.INCIDENTS_FILE_EXTENSION,
            video_codec=self.parameters.INCIDENTS_VIDEO_CODEC,
            pre_recorder=fire_pre_recorder,
            annotator=fire_annotator,
        )

        direct_fire_detection_evaluator = DirectFireDetectionEvaluator(
            target_class_index=self.parameters.FIRE_CLASS_INDEX,
            target_minimum_confidence=self.parameters.FIRE_MINIMUM_CONFIDENCE,
            target_minimum_coverage=self.parameters.FIRE_MINIMUM_COVERAGE,
            detection_temporal_filters=[
                PresenceTemporalFilter(
                    deque_length=self.parameters.FIRE_DETECT_DEQUE_MAX_LENGTH_LEVEL_1,
                    threshold=self.parameters.FIRE_DETECT_DEQUE_THRESHOLD_LEVEL_1,
                ),
                PresenceTemporalFilter(
                    deque_length=self.parameters.FIRE_DETECT_DEQUE_MAX_LENGTH_LEVEL_2,
                    threshold=self.parameters.FIRE_DETECT_DEQUE_THRESHOLD_LEVEL_2,
                ),
                PresenceTemporalFilter(
                    deque_length=self.parameters.FIRE_DETECT_DEQUE_MAX_LENGTH_LEVEL_3,
                    threshold=self.parameters.FIRE_DETECT_DEQUE_THRESHOLD_LEVEL_3,
                ),
            ],
            undetection_temporal_filter=PresenceTemporalFilter(
                deque_length=self.parameters.FIRE_UNDETECT_DEQUE_MAX_LENGTH,
                threshold=self.parameters.FIRE_UNDETECT_DEQUE_THRESHOLD,
            ),
            annotator=fire_annotator,
            pre_recorder=fire_pre_recorder,
            incident_recorder=direct_fire_incident_recorder,
            on_detected=self._activation_controller.activate,
            on_not_detected=self._activation_controller.deactivate,
            show=self.parameters.SHOW,
        )

        smoke_pre_recorder = PreRecorder(
            num_frames=self.parameters.MAX_PROCESSED_FPS
            * self.parameters.INCIDENTS_PRE_RECORD_TIME_SECONDS,
        )

        smoke_annotator = SmokeAnnotator(
            target_class_index=self.parameters.SMOKE_CLASS_INDEX
        )

        spreading_smoke_incident_recorder = IncidentRecorder(
            save_dir=extended_incidents_dir,
            max_days_age=self.parameters.INCIDENTS_MAX_AGE_DAYS,
            max_occurrences=self.parameters.INCIDENTS_MAX_OCCURRENCES,
            frames_per_second=self.parameters.MAX_PROCESSED_FPS,
            frame_width=self.parameters.INCIDENTS_FRAME_WIDTH,
            frame_height=self.parameters.INCIDENTS_FRAME_HEIGHT,
            file_extension=self.parameters.INCIDENTS_FILE_EXTENSION,
            video_codec=self.parameters.INCIDENTS_VIDEO_CODEC,
            pre_recorder=smoke_pre_recorder,
            annotator=smoke_annotator,
        )

        spreading_smoke_tracker = IOSTracker(
            lost_track_buffer_size=self.parameters.SMOKE_IOS_TRACKER_LOST_TRACK_BUFFER,
            track_activation_minimum_confidence=self.parameters.SMOKE_TRACKER_ACTIVATION_CONFIDENCE,
            minimum_ios=self.parameters.SMOKE_TRACKER_MINIMUM_IOS,
            minimum_box_size_factor=self.parameters.SMOKE_TRACKER_MINIMUM_BOX_SIZE_FACTOR,
        )

        spreading_smoke_temporal_filters = [
            LinearRegressionTemporalFilter(
                mode=self.parameters.SMOKE_DETECT_DEQUE_CENTROID_MODE_LEVEL_1,
                value_getter=CentroidYValueGetter(),
                deque_length=self.parameters.SMOKE_DETECT_DEQUE_CENTROID_MAX_LENGTH_LEVEL_1,
                growth=self.parameters.SMOKE_DETECT_DEQUE_CENTROID_GROWTH_PER_FRAME_LEVEL_1,
            ),
            LinearRegressionTemporalFilter(
                mode=self.parameters.SMOKE_DETECT_DEQUE_CENTROID_MODE_LEVEL_2,
                value_getter=CentroidYValueGetter(),
                deque_length=self.parameters.SMOKE_DETECT_DEQUE_CENTROID_MAX_LENGTH_LEVEL_2,
                growth=self.parameters.SMOKE_DETECT_DEQUE_CENTROID_GROWTH_PER_FRAME_LEVEL_2,
            ),
            LinearRegressionTemporalFilter(
                mode=self.parameters.SMOKE_DETECT_DEQUE_CENTROID_MODE_LEVEL_3,
                value_getter=CentroidYValueGetter(),
                deque_length=self.parameters.SMOKE_DETECT_DEQUE_CENTROID_MAX_LENGTH_LEVEL_3,
                growth=self.parameters.SMOKE_DETECT_DEQUE_CENTROID_GROWTH_PER_FRAME_LEVEL_3,
            ),
            LinearRegressionTemporalFilter(
                mode=self.parameters.SMOKE_DETECT_DEQUE_COVERAGE_MODE_LEVEL_1,
                value_getter=CoverageValueGetter(),
                deque_length=self.parameters.SMOKE_DETECT_DEQUE_COVERAGE_MAX_LENGTH_LEVEL_1,
                growth=self.parameters.SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_PER_FRAME_LEVEL_1,
            ),
            LinearRegressionTemporalFilter(
                mode=self.parameters.SMOKE_DETECT_DEQUE_COVERAGE_MODE_LEVEL_2,
                value_getter=CoverageValueGetter(),
                deque_length=self.parameters.SMOKE_DETECT_DEQUE_COVERAGE_MAX_LENGTH_LEVEL_2,
                growth=self.parameters.SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_PER_FRAME_LEVEL_2,
            ),
            LinearRegressionTemporalFilter(
                mode=self.parameters.SMOKE_DETECT_DEQUE_COVERAGE_MODE_LEVEL_3,
                value_getter=CoverageValueGetter(),
                deque_length=self.parameters.SMOKE_DETECT_DEQUE_COVERAGE_MAX_LENGTH_LEVEL_3,
                growth=self.parameters.SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_PER_FRAME_LEVEL_3,
            ),
        ]

        spreading_smoke_detection_evaluator = SpreadingSmokeDetectionEvaluator(
            target_class_index=self.parameters.SMOKE_CLASS_INDEX,
            tracker=spreading_smoke_tracker,
            temporal_filters=spreading_smoke_temporal_filters,
            annotator=smoke_annotator,
            pre_recorder=smoke_pre_recorder,
            incident_recorder=spreading_smoke_incident_recorder,
            on_detected=self._activation_controller.activate,
            on_not_detected=self._activation_controller.deactivate,
            show=self.parameters.SHOW,
        )

        real_time_monitoring_engine = RealTimeMonitoringEngine(
            video_source=self.parameters.VIDEO_STREAM_URL,
            max_processed_fps=self.parameters.MAX_PROCESSED_FPS,
            frame_processor=frame_processor,
            detection_evaluators=[
                direct_fire_detection_evaluator,
                spreading_smoke_detection_evaluator,
            ],
            logger=logger,
            stream_buffers={
                direct_fire_detection_evaluator.name: self.stream_buffers["fire"],
                spreading_smoke_detection_evaluator.name: self.stream_buffers["smoke"],
            },
            metadata_registrator=self._metadata_registrator
        )

        real_time_monitoring_engine.monitor(
            retry_count=self.parameters.RETRY_COUNT,
            retry_interval_seconds=self.parameters.RETRY_INTERVAL_SECONDS,
            is_stopped_event=self._is_stopped_event,
            is_running_event=self._is_running_event,
            is_retrying_event=self._is_retrying_event,
        )

    def start(self):
        self.thread = threading.Thread(target=self._monitor, daemon=True)
        self._is_stopped_event = threading.Event()
        self._is_running_event = threading.Event()
        self._is_retrying_event = threading.Event()
        self._is_detected_event = threading.Event()

        self.thread.start()
        self._is_running_event.wait(timeout=10.0)

    def stop(self):
        self._activation_controller.clear()
        self._metadata_registrator.reset()

        if self._is_stopped_event is not None:
            self._is_stopped_event.set()
        if self._is_running_event is not None:
            self._is_running_event.clear()
        if self._is_retrying_event is not None:
            self._is_retrying_event.clear()
        if self._is_detected_event is not None:
            self._is_detected_event.clear()

        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=1.0)

    def restart(self):
        self.stop()
        self.start()

    def status(self):
        if self._is_retrying_event is not None and self._is_retrying_event.is_set():
            return MONITORING_SESSION_STATUS.RETRYING

        if self._is_running_event is not None and self._is_running_event.is_set():
            return MONITORING_SESSION_STATUS.RUNNING

        if self._is_stopped_event is not None and self._is_stopped_event.is_set():
            return MONITORING_SESSION_STATUS.STOPPED

        return MONITORING_SESSION_STATUS.READY
