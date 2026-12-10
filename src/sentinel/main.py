import argparse
import traceback
from pathlib import Path

import onnxruntime as ort
from onnxruntime import InferenceSession

from sentinel.actuator_controller import ActuatorController
from sentinel.annotators.fire_annotator import FireAnnotator
from sentinel.annotators.smoke_annotator import SmokeAnnotator
from sentinel.config import config
from sentinel.detection_evaluators.direct_fire_detection_evaluator import (
    DirectFireDetectionEvaluator,
)
from sentinel.detection_evaluators.spreading_smoke_detection_evaluator import (
    SpreadingSmokeDetectionEvaluator,
)
from sentinel.frame_processor import Detection, FrameProcessor
from sentinel.logger import logger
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
from sentinel.video_inference_engine import VideoInferenceEngine

argument_parser = argparse.ArgumentParser()
argument_parser.add_argument(
    "-i", "--inference", action="store_true", help="Execute Inference"
)

arguments = argument_parser.parse_args()

inference_mode = arguments and arguments.inference

actuator_controller = ActuatorController(
    actuator_activate_url=config.SIREN_ACTIVATE_URL,
    actuator_deactivate_url=config.SIREN_DEACTIVATE_URL,
    on_exception=lambda e: logger.error(traceback.format_exc()),
)


def load_model(model_path: Path | str) -> InferenceSession:
    return ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])


def on_detected(detections: list[Detection]):
    total_fire_coverage = 0
    total_fire_instances = 0

    for row in detections:
        if row.class_index != config.FIRE_CLASS_INDEX:
            continue

        total_fire_coverage += row.mask_coverage
        total_fire_instances += 1

    if total_fire_instances == 0:
        return

    mean_fire_coverage = total_fire_coverage / total_fire_instances

    logger.info(
        f"Fogo detectado e cobrindo {mean_fire_coverage:.2%} da cobertura da imagem de vídeo"
    )

    actuator_controller.activate()


def on_not_detected():
    actuator_controller.deactivate()


def init():
    model = load_model(config.ONNX_MODEL_PATH)

    frame_processor = FrameProcessor(
        session=model,
        image_size=config.PREPROCESSING_FRAME_SIZE,
        min_confidence=config.PROCESSING_MINIMUM_CONFIDENCE,
        min_iou=config.PROCESSING_MINIMUM_NMS_IOU,
        class_names=config.CLASS_NAMES,
        on_exception=lambda e: logger.error(traceback.format_exc()),
    )

    fire_pre_recorder = PreRecorder(
        num_frames=config.MAX_PROCESSED_FPS * config.INCIDENTS_PRE_RECORD_TIME_SECONDS,
    )

    fire_annotator = FireAnnotator()

    direct_fire_incident_recorder = IncidentRecorder(
        save_dir=config.INCIDENTS_DIR,
        max_days_age=config.INCIDENTS_MAX_AGE_DAYS,
        max_occurrences=config.INCIDENTS_MAX_OCCURRENCES,
        frames_per_second=config.MAX_PROCESSED_FPS,
        frame_width=config.INCIDENTS_FRAME_WIDTH,
        frame_height=config.INCIDENTS_FRAME_HEIGHT,
        pre_recorder=fire_pre_recorder,
        annotator=fire_annotator,
    )

    direct_fire_detection_evaluator = DirectFireDetectionEvaluator(
        target_class_index=config.FIRE_CLASS_INDEX,
        target_minimum_confidence=config.FIRE_MINIMUM_CONFIDENCE,
        target_minimum_coverage=config.FIRE_MINIMUM_COVERAGE,
        detection_temporal_filters=[
            PresenceTemporalFilter(
                deque_length=config.FIRE_DETECT_DEQUE_MAX_LENGTH_LEVEL_1,
                threshold=config.FIRE_DETECT_DEQUE_THRESHOLD_LEVEL_1,
            ),
            PresenceTemporalFilter(
                deque_length=config.FIRE_DETECT_DEQUE_MAX_LENGTH_LEVEL_2,
                threshold=config.FIRE_DETECT_DEQUE_THRESHOLD_LEVEL_2,
            ),
            PresenceTemporalFilter(
                deque_length=config.FIRE_DETECT_DEQUE_MAX_LENGTH_LEVEL_3,
                threshold=config.FIRE_DETECT_DEQUE_THRESHOLD_LEVEL_3,
            ),
        ],
        undetection_temporal_filter=PresenceTemporalFilter(
            deque_length=config.FIRE_UNDETECT_DEQUE_MAX_LENGTH,
            threshold=config.FIRE_UNDETECT_DEQUE_THRESHOLD,
        ),
        annotator=fire_annotator,
        pre_recorder=fire_pre_recorder,
        incident_recorder=direct_fire_incident_recorder,
        on_detected=on_detected,
        on_not_detected=on_not_detected,
        show=config.SHOW,
    )

    smoke_pre_recorder = PreRecorder(
        num_frames=config.MAX_PROCESSED_FPS * config.INCIDENTS_PRE_RECORD_TIME_SECONDS,
    )

    smoke_annotator = SmokeAnnotator()

    spreading_smoke_incident_recorder = IncidentRecorder(
        save_dir=config.INCIDENTS_DIR,
        max_days_age=config.INCIDENTS_MAX_AGE_DAYS,
        max_occurrences=config.INCIDENTS_MAX_OCCURRENCES,
        frames_per_second=config.MAX_PROCESSED_FPS,
        frame_width=config.INCIDENTS_FRAME_WIDTH,
        frame_height=config.INCIDENTS_FRAME_HEIGHT,
        pre_recorder=smoke_pre_recorder,
        annotator=smoke_annotator,
    )

    spreading_smoke_tracker = IOSTracker(
        lost_track_buffer_size=config.SMOKE_IOS_TRACKER_LOST_TRACK_BUFFER,
        track_activation_minimum_confidence=config.SMOKE_TRACKER_ACTIVATION_CONFIDENCE,
        minimum_ios=config.SMOKE_TRACKER_MINIMUM_IOS,
        minimum_box_size_factor=config.SMOKE_TRACKER_MINIMUM_BOX_SIZE_FACTOR,
    )

    spreading_smoke_temporal_filters = [
        LinearRegressionTemporalFilter(
            mode=config.SMOKE_DETECT_DEQUE_CENTROID_MODE_LEVEL_1,
            value_getter=CentroidYValueGetter(),
            deque_length=config.SMOKE_DETECT_DEQUE_CENTROID_MAX_LENGTH_LEVEL_1,
            growth=config.SMOKE_DETECT_DEQUE_CENTROID_GROWTH_PER_FRAME_LEVEL_1,
        ),
        LinearRegressionTemporalFilter(
            mode=config.SMOKE_DETECT_DEQUE_CENTROID_MODE_LEVEL_2,
            value_getter=CentroidYValueGetter(),
            deque_length=config.SMOKE_DETECT_DEQUE_CENTROID_MAX_LENGTH_LEVEL_2,
            growth=config.SMOKE_DETECT_DEQUE_CENTROID_GROWTH_PER_FRAME_LEVEL_2,
        ),
        LinearRegressionTemporalFilter(
            mode=config.SMOKE_DETECT_DEQUE_CENTROID_MODE_LEVEL_3,
            value_getter=CentroidYValueGetter(),
            deque_length=config.SMOKE_DETECT_DEQUE_CENTROID_MAX_LENGTH_LEVEL_3,
            growth=config.SMOKE_DETECT_DEQUE_CENTROID_GROWTH_PER_FRAME_LEVEL_3,
        ),
        LinearRegressionTemporalFilter(
            mode=config.SMOKE_DETECT_DEQUE_COVERAGE_MODE_LEVEL_1,
            value_getter=CoverageValueGetter(),
            deque_length=config.SMOKE_DETECT_DEQUE_COVERAGE_MAX_LENGTH_LEVEL_1,
            growth=config.SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_PER_FRAME_LEVEL_1,
        ),
        LinearRegressionTemporalFilter(
            mode=config.SMOKE_DETECT_DEQUE_COVERAGE_MODE_LEVEL_2,
            value_getter=CoverageValueGetter(),
            deque_length=config.SMOKE_DETECT_DEQUE_COVERAGE_MAX_LENGTH_LEVEL_2,
            growth=config.SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_PER_FRAME_LEVEL_2,
        ),
        LinearRegressionTemporalFilter(
            mode=config.SMOKE_DETECT_DEQUE_COVERAGE_MODE_LEVEL_3,
            value_getter=CoverageValueGetter(),
            deque_length=config.SMOKE_DETECT_DEQUE_COVERAGE_MAX_LENGTH_LEVEL_3,
            growth=config.SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_PER_FRAME_LEVEL_3,
        ),
    ]

    spreading_smoke_detection_evaluator = SpreadingSmokeDetectionEvaluator(
        target_class_index=config.SMOKE_CLASS_INDEX,
        tracker=spreading_smoke_tracker,
        temporal_filters=spreading_smoke_temporal_filters,
        annotator=smoke_annotator,
        pre_recorder=smoke_pre_recorder,
        incident_recorder=spreading_smoke_incident_recorder,
        on_detected=on_detected,
        on_not_detected=on_not_detected,
        show=config.SHOW,
    )

    if inference_mode:
        video_inference_engine = VideoInferenceEngine(
            max_processed_fps=config.MAX_PROCESSED_FPS,
            frame_processor=frame_processor,
            detection_evaluators=[
                direct_fire_detection_evaluator,
                spreading_smoke_detection_evaluator,
            ],
            on_exception=lambda e: logger.error(traceback.format_exc()),
        )

        video_inference_engine.infer(
            input_dir=config.INFER_INPUT_DIR, output_dir=config.INFER_OUTPUT_DIR
        )


    else:
        real_time_monitoring_engine = RealTimeMonitoringEngine(
            video_source=config.VIDEO_STREAM_URL,
            max_processed_fps=config.MAX_PROCESSED_FPS,
            frame_processor=frame_processor,
            detection_evaluators=[
                direct_fire_detection_evaluator,
                spreading_smoke_detection_evaluator,
            ],
            on_exception=lambda e: logger.error(traceback.format_exc()),
        )

        real_time_monitoring_engine.monitor(
            retry_count=config.RETRY_COUNT,
            retry_interval_seconds=config.RETRY_INTERVAL_SECONDS,
        )


if __name__ == "__main__":
    # Persistir configurações da câmera no ESP32

    init()
