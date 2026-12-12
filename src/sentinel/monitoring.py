import threading
from pathlib import Path
from typing import NamedTuple

import onnxruntime as ort
from onnxruntime import InferenceSession

from sentinel.actuator_controller import ActuatorController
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
from sentinel.monitoring_init_params import MonitoringInitParams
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


class MonitoringSession:
    id: str
    model: InferenceSession
    params: MonitoringInitParams
    thread: threading.Thread | None = None
    _is_retrying_event: threading.Event | None = None
    _is_running_event: threading.Event | None = None
    _is_stopped_event: threading.Event | None = None

    def __init__(self, id: str, params: MonitoringInitParams):
        self.id = id
        self.params = params

    def to_dict(self):
        return {
            "id": self.id,
            "status": self.status(),
            "params": dict(self.params)
        }
                                                                                    
    def _load_model(self, model_path: Path | str) -> InferenceSession:
        self.model = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

        return self.model

    def _monitor(self):
        model = self._load_model(self.params.ONNX_MODEL_PATH)
        logger = Logger(log_dir=self.params.LOGS_DIR, max_days_age=self.params.LOGS_MAX_AGE_DAYS)
        
        actuator_controller = ActuatorController(
            actuator_activate_url=self.params.SIREN_ACTIVATE_URL,
            actuator_deactivate_url=self.params.SIREN_DEACTIVATE_URL,
            logger=logger
        )

        frame_processor = FrameProcessor(
            session=model,
            image_size=self.params.PREPROCESSING_FRAME_SIZE,
            min_confidence=self.params.PROCESSING_MINIMUM_CONFIDENCE,
            min_iou=self.params.PROCESSING_MINIMUM_NMS_IOU,
            class_names=self.params.CLASS_NAMES,
            logger=logger
        )

        fire_pre_recorder = PreRecorder(
            num_frames=self.params.MAX_PROCESSED_FPS * self.params.INCIDENTS_PRE_RECORD_TIME_SECONDS,
        )

        fire_annotator = FireAnnotator(target_class_index=self.params.FIRE_CLASS_INDEX)

        direct_fire_incident_recorder = IncidentRecorder(
            save_dir=self.params.INCIDENTS_DIR,
            max_days_age=self.params.INCIDENTS_MAX_AGE_DAYS,
            max_occurrences=self.params.INCIDENTS_MAX_OCCURRENCES,
            frames_per_second=self.params.MAX_PROCESSED_FPS,
            frame_width=self.params.INCIDENTS_FRAME_WIDTH,
            frame_height=self.params.INCIDENTS_FRAME_HEIGHT,
            pre_recorder=fire_pre_recorder,
            annotator=fire_annotator,
        )

        direct_fire_detection_evaluator = DirectFireDetectionEvaluator(
            target_class_index=self.params.FIRE_CLASS_INDEX,
            target_minimum_confidence=self.params.FIRE_MINIMUM_CONFIDENCE,
            target_minimum_coverage=self.params.FIRE_MINIMUM_COVERAGE,
            detection_temporal_filters=[
                PresenceTemporalFilter(
                    deque_length=self.params.FIRE_DETECT_DEQUE_MAX_LENGTH_LEVEL_1,
                    threshold=self.params.FIRE_DETECT_DEQUE_THRESHOLD_LEVEL_1,
                ),
                PresenceTemporalFilter(
                    deque_length=self.params.FIRE_DETECT_DEQUE_MAX_LENGTH_LEVEL_2,
                    threshold=self.params.FIRE_DETECT_DEQUE_THRESHOLD_LEVEL_2,
                ),
                PresenceTemporalFilter(
                    deque_length=self.params.FIRE_DETECT_DEQUE_MAX_LENGTH_LEVEL_3,
                    threshold=self.params.FIRE_DETECT_DEQUE_THRESHOLD_LEVEL_3,
                ),
            ],
            undetection_temporal_filter=PresenceTemporalFilter(
                deque_length=self.params.FIRE_UNDETECT_DEQUE_MAX_LENGTH,
                threshold=self.params.FIRE_UNDETECT_DEQUE_THRESHOLD,
            ),
            annotator=fire_annotator,
            pre_recorder=fire_pre_recorder,
            incident_recorder=direct_fire_incident_recorder,
            on_detected=actuator_controller.activate,
            on_not_detected=actuator_controller.deactivate,
            show=self.params.SHOW,
        )

        smoke_pre_recorder = PreRecorder(
            num_frames=self.params.MAX_PROCESSED_FPS * self.params.INCIDENTS_PRE_RECORD_TIME_SECONDS,
        )

        smoke_annotator = SmokeAnnotator(target_class_index=self.params.SMOKE_CLASS_INDEX)

        spreading_smoke_incident_recorder = IncidentRecorder(
            save_dir=self.params.INCIDENTS_DIR,
            max_days_age=self.params.INCIDENTS_MAX_AGE_DAYS,
            max_occurrences=self.params.INCIDENTS_MAX_OCCURRENCES,
            frames_per_second=self.params.MAX_PROCESSED_FPS,
            frame_width=self.params.INCIDENTS_FRAME_WIDTH,
            frame_height=self.params.INCIDENTS_FRAME_HEIGHT,
            pre_recorder=smoke_pre_recorder,
            annotator=smoke_annotator,
        )

        spreading_smoke_tracker = IOSTracker(
            lost_track_buffer_size=self.params.SMOKE_IOS_TRACKER_LOST_TRACK_BUFFER,
            track_activation_minimum_confidence=self.params.SMOKE_TRACKER_ACTIVATION_CONFIDENCE,
            minimum_ios=self.params.SMOKE_TRACKER_MINIMUM_IOS,
            minimum_box_size_factor=self.params.SMOKE_TRACKER_MINIMUM_BOX_SIZE_FACTOR,
        )

        spreading_smoke_temporal_filters = [
            LinearRegressionTemporalFilter(
                mode=self.params.SMOKE_DETECT_DEQUE_CENTROID_MODE_LEVEL_1,
                value_getter=CentroidYValueGetter(),
                deque_length=self.params.SMOKE_DETECT_DEQUE_CENTROID_MAX_LENGTH_LEVEL_1,
                growth=self.params.SMOKE_DETECT_DEQUE_CENTROID_GROWTH_PER_FRAME_LEVEL_1,
            ),
            LinearRegressionTemporalFilter(
                mode=self.params.SMOKE_DETECT_DEQUE_CENTROID_MODE_LEVEL_2,
                value_getter=CentroidYValueGetter(),
                deque_length=self.params.SMOKE_DETECT_DEQUE_CENTROID_MAX_LENGTH_LEVEL_2,
                growth=self.params.SMOKE_DETECT_DEQUE_CENTROID_GROWTH_PER_FRAME_LEVEL_2,
            ),
            LinearRegressionTemporalFilter(
                mode=self.params.SMOKE_DETECT_DEQUE_CENTROID_MODE_LEVEL_3,
                value_getter=CentroidYValueGetter(),
                deque_length=self.params.SMOKE_DETECT_DEQUE_CENTROID_MAX_LENGTH_LEVEL_3,
                growth=self.params.SMOKE_DETECT_DEQUE_CENTROID_GROWTH_PER_FRAME_LEVEL_3,
            ),
            LinearRegressionTemporalFilter(
                mode=self.params.SMOKE_DETECT_DEQUE_COVERAGE_MODE_LEVEL_1,
                value_getter=CoverageValueGetter(),
                deque_length=self.params.SMOKE_DETECT_DEQUE_COVERAGE_MAX_LENGTH_LEVEL_1,
                growth=self.params.SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_PER_FRAME_LEVEL_1,
            ),
            LinearRegressionTemporalFilter(
                mode=self.params.SMOKE_DETECT_DEQUE_COVERAGE_MODE_LEVEL_2,
                value_getter=CoverageValueGetter(),
                deque_length=self.params.SMOKE_DETECT_DEQUE_COVERAGE_MAX_LENGTH_LEVEL_2,
                growth=self.params.SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_PER_FRAME_LEVEL_2,
            ),
            LinearRegressionTemporalFilter(
                mode=self.params.SMOKE_DETECT_DEQUE_COVERAGE_MODE_LEVEL_3,
                value_getter=CoverageValueGetter(),
                deque_length=self.params.SMOKE_DETECT_DEQUE_COVERAGE_MAX_LENGTH_LEVEL_3,
                growth=self.params.SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_PER_FRAME_LEVEL_3,
            ),
        ]

        spreading_smoke_detection_evaluator = SpreadingSmokeDetectionEvaluator(
            target_class_index=self.params.SMOKE_CLASS_INDEX,
            tracker=spreading_smoke_tracker,
            temporal_filters=spreading_smoke_temporal_filters,
            annotator=smoke_annotator,
            pre_recorder=smoke_pre_recorder,
            incident_recorder=spreading_smoke_incident_recorder,
            on_detected=actuator_controller.activate,
            on_not_detected=actuator_controller.deactivate,
            show=self.params.SHOW,
        )

        real_time_monitoring_engine = RealTimeMonitoringEngine(
            video_source=self.params.VIDEO_STREAM_URL,
            max_processed_fps=self.params.MAX_PROCESSED_FPS,
            frame_processor=frame_processor,
            detection_evaluators=[
                direct_fire_detection_evaluator,
                spreading_smoke_detection_evaluator,
            ],
            logger=logger,
        )

        real_time_monitoring_engine.monitor(
            retry_count=self.params.RETRY_COUNT,
            retry_interval_seconds=self.params.RETRY_INTERVAL_SECONDS,
            is_stopped_event=self._is_stopped_event,
            is_running_event=self._is_running_event,
            is_retrying_event=self._is_retrying_event,
        )

    def start(self):
        self.thread = threading.Thread(target=self._monitor, daemon=True)
        self._is_stopped_event = threading.Event()
        self._is_running_event = threading.Event()
        self._is_retrying_event = threading.Event()

        self.thread.start()
        self._is_running_event.wait(timeout=10.0)

    def stop(self):
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=1.0)

        if self._is_stopped_event is not None: self._is_stopped_event.set()
        if self._is_running_event is not None: self._is_running_event.clear()
        if self._is_retrying_event is not None: self._is_retrying_event.clear()

    def status(self):
        if self._is_retrying_event is not None and self._is_retrying_event.is_set():
            return MONITORING_SESSION_STATUS.RETRYING

        if self._is_running_event is not None and self._is_running_event.is_set():
            return MONITORING_SESSION_STATUS.RUNNING

        if self._is_stopped_event is not None and self._is_stopped_event.is_set():
            return MONITORING_SESSION_STATUS.STOPPED

        return MONITORING_SESSION_STATUS.READY
