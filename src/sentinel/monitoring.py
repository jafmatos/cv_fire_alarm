import traceback
from pathlib import Path

import onnxruntime as ort
from onnxruntime import InferenceSession

from sentinel.actuator_controller import ActuatorController
from sentinel.annotators.fire_annotator import FireAnnotator
from sentinel.annotators.smoke_annotator import SmokeAnnotator
from sentinel.monitoring_init_params import MonitoringInitParams
from sentinel.detection_evaluators.direct_fire_detection_evaluator import (
    DirectFireDetectionEvaluator,
)
from sentinel.detection_evaluators.spreading_smoke_detection_evaluator import (
    SpreadingSmokeDetectionEvaluator,
)
from sentinel.frame_processor import FrameProcessor, Detection
from sentinel.logger import Logger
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


def load_model(model_path: Path | str) -> InferenceSession:
    return ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])


def init(params: MonitoringInitParams):
    model = load_model(params.ONNX_MODEL_PATH)
    logger = Logger(log_dir=params.LOGS_DIR, max_days_age=params.LOGS_MAX_AGE_DAYS)
    
    actuator_controller = ActuatorController(
        actuator_activate_url=params.SIREN_ACTIVATE_URL,
        actuator_deactivate_url=params.SIREN_DEACTIVATE_URL,
        logger=logger
    )


    def on_detected(_detections: list[Detection]):
        actuator_controller.activate()


    def on_not_detected():
        actuator_controller.deactivate()


    frame_processor = FrameProcessor(
        session=model,
        image_size=params.PREPROCESSING_FRAME_SIZE,
        min_confidence=params.PROCESSING_MINIMUM_CONFIDENCE,
        min_iou=params.PROCESSING_MINIMUM_NMS_IOU,
        class_names=params.CLASS_NAMES,
        on_exception=lambda e: logger.error(traceback.format_exc()),
    )

    fire_pre_recorder = PreRecorder(
        num_frames=params.MAX_PROCESSED_FPS * params.INCIDENTS_PRE_RECORD_TIME_SECONDS,
    )

    fire_annotator = FireAnnotator(target_class_index=params.FIRE_CLASS_INDEX)

    direct_fire_incident_recorder = IncidentRecorder(
        save_dir=params.INCIDENTS_DIR,
        max_days_age=params.INCIDENTS_MAX_AGE_DAYS,
        max_occurrences=params.INCIDENTS_MAX_OCCURRENCES,
        frames_per_second=params.MAX_PROCESSED_FPS,
        frame_width=params.INCIDENTS_FRAME_WIDTH,
        frame_height=params.INCIDENTS_FRAME_HEIGHT,
        pre_recorder=fire_pre_recorder,
        annotator=fire_annotator,
    )

    direct_fire_detection_evaluator = DirectFireDetectionEvaluator(
        target_class_index=params.FIRE_CLASS_INDEX,
        target_minimum_confidence=params.FIRE_MINIMUM_CONFIDENCE,
        target_minimum_coverage=params.FIRE_MINIMUM_COVERAGE,
        detection_temporal_filters=[
            PresenceTemporalFilter(
                deque_length=params.FIRE_DETECT_DEQUE_MAX_LENGTH_LEVEL_1,
                threshold=params.FIRE_DETECT_DEQUE_THRESHOLD_LEVEL_1,
            ),
            PresenceTemporalFilter(
                deque_length=params.FIRE_DETECT_DEQUE_MAX_LENGTH_LEVEL_2,
                threshold=params.FIRE_DETECT_DEQUE_THRESHOLD_LEVEL_2,
            ),
            PresenceTemporalFilter(
                deque_length=params.FIRE_DETECT_DEQUE_MAX_LENGTH_LEVEL_3,
                threshold=params.FIRE_DETECT_DEQUE_THRESHOLD_LEVEL_3,
            ),
        ],
        undetection_temporal_filter=PresenceTemporalFilter(
            deque_length=params.FIRE_UNDETECT_DEQUE_MAX_LENGTH,
            threshold=params.FIRE_UNDETECT_DEQUE_THRESHOLD,
        ),
        annotator=fire_annotator,
        pre_recorder=fire_pre_recorder,
        incident_recorder=direct_fire_incident_recorder,
        on_detected=on_detected,
        on_not_detected=on_not_detected,
        show=params.SHOW,
    )

    smoke_pre_recorder = PreRecorder(
        num_frames=params.MAX_PROCESSED_FPS * params.INCIDENTS_PRE_RECORD_TIME_SECONDS,
    )

    smoke_annotator = SmokeAnnotator(target_class_index=params.SMOKE_CLASS_INDEX)

    spreading_smoke_incident_recorder = IncidentRecorder(
        save_dir=params.INCIDENTS_DIR,
        max_days_age=params.INCIDENTS_MAX_AGE_DAYS,
        max_occurrences=params.INCIDENTS_MAX_OCCURRENCES,
        frames_per_second=params.MAX_PROCESSED_FPS,
        frame_width=params.INCIDENTS_FRAME_WIDTH,
        frame_height=params.INCIDENTS_FRAME_HEIGHT,
        pre_recorder=smoke_pre_recorder,
        annotator=smoke_annotator,
    )

    spreading_smoke_tracker = IOSTracker(
        lost_track_buffer_size=params.SMOKE_IOS_TRACKER_LOST_TRACK_BUFFER,
        track_activation_minimum_confidence=params.SMOKE_TRACKER_ACTIVATION_CONFIDENCE,
        minimum_ios=params.SMOKE_TRACKER_MINIMUM_IOS,
        minimum_box_size_factor=params.SMOKE_TRACKER_MINIMUM_BOX_SIZE_FACTOR,
    )

    spreading_smoke_temporal_filters = [
        LinearRegressionTemporalFilter(
            mode=params.SMOKE_DETECT_DEQUE_CENTROID_MODE_LEVEL_1,
            value_getter=CentroidYValueGetter(),
            deque_length=params.SMOKE_DETECT_DEQUE_CENTROID_MAX_LENGTH_LEVEL_1,
            growth=params.SMOKE_DETECT_DEQUE_CENTROID_GROWTH_PER_FRAME_LEVEL_1,
        ),
        LinearRegressionTemporalFilter(
            mode=params.SMOKE_DETECT_DEQUE_CENTROID_MODE_LEVEL_2,
            value_getter=CentroidYValueGetter(),
            deque_length=params.SMOKE_DETECT_DEQUE_CENTROID_MAX_LENGTH_LEVEL_2,
            growth=params.SMOKE_DETECT_DEQUE_CENTROID_GROWTH_PER_FRAME_LEVEL_2,
        ),
        LinearRegressionTemporalFilter(
            mode=params.SMOKE_DETECT_DEQUE_CENTROID_MODE_LEVEL_3,
            value_getter=CentroidYValueGetter(),
            deque_length=params.SMOKE_DETECT_DEQUE_CENTROID_MAX_LENGTH_LEVEL_3,
            growth=params.SMOKE_DETECT_DEQUE_CENTROID_GROWTH_PER_FRAME_LEVEL_3,
        ),
        LinearRegressionTemporalFilter(
            mode=params.SMOKE_DETECT_DEQUE_COVERAGE_MODE_LEVEL_1,
            value_getter=CoverageValueGetter(),
            deque_length=params.SMOKE_DETECT_DEQUE_COVERAGE_MAX_LENGTH_LEVEL_1,
            growth=params.SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_PER_FRAME_LEVEL_1,
        ),
        LinearRegressionTemporalFilter(
            mode=params.SMOKE_DETECT_DEQUE_COVERAGE_MODE_LEVEL_2,
            value_getter=CoverageValueGetter(),
            deque_length=params.SMOKE_DETECT_DEQUE_COVERAGE_MAX_LENGTH_LEVEL_2,
            growth=params.SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_PER_FRAME_LEVEL_2,
        ),
        LinearRegressionTemporalFilter(
            mode=params.SMOKE_DETECT_DEQUE_COVERAGE_MODE_LEVEL_3,
            value_getter=CoverageValueGetter(),
            deque_length=params.SMOKE_DETECT_DEQUE_COVERAGE_MAX_LENGTH_LEVEL_3,
            growth=params.SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_PER_FRAME_LEVEL_3,
        ),
    ]

    spreading_smoke_detection_evaluator = SpreadingSmokeDetectionEvaluator(
        target_class_index=params.SMOKE_CLASS_INDEX,
        tracker=spreading_smoke_tracker,
        temporal_filters=spreading_smoke_temporal_filters,
        annotator=smoke_annotator,
        pre_recorder=smoke_pre_recorder,
        incident_recorder=spreading_smoke_incident_recorder,
        on_detected=on_detected,
        on_not_detected=on_not_detected,
        show=params.SHOW,
    )

    real_time_monitoring_engine = RealTimeMonitoringEngine(
        video_source=params.VIDEO_STREAM_URL,
        max_processed_fps=params.MAX_PROCESSED_FPS,
        frame_processor=frame_processor,
        detection_evaluators=[
            direct_fire_detection_evaluator,
            spreading_smoke_detection_evaluator,
        ],
        logger=logger,
    )

    real_time_monitoring_engine.monitor(
        retry_count=params.RETRY_COUNT,
        retry_interval_seconds=params.RETRY_INTERVAL_SECONDS,
    )
