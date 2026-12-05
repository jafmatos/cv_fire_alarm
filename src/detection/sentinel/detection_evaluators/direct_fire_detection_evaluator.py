import cv2
from collections.abc import Callable
from datetime import datetime

from cv2.typing import MatLike

from detection.sentinel.annotators.base_annotator import BaseAnnotator
from detection.sentinel.detection_evaluators.base_detection_evaluator import (
    BaseDetectionEvaluator,
)
from detection.sentinel.frame_processor import Detection
from detection.sentinel.recording.incident_recorder import IncidentRecorder
from detection.sentinel.recording.pre_recorder import PreRecorder
from detection.sentinel.temporal_filters.presence_temporal_filter import (
    PresenceTemporalFilter,
)


class DirectFireDetectionEvaluator(BaseDetectionEvaluator):
    target_class_index: int
    target_minimum_confidence: float
    target_minimum_coverage: float
    is_object_currently_detected: bool = False
    detection_temporal_filters: list[PresenceTemporalFilter]
    undetection_temporal_filter: PresenceTemporalFilter
    pre_recorder: PreRecorder | None
    incident_recorder: IncidentRecorder | None
    on_detected: Callable[[list[Detection]], None]
    on_not_detected: Callable[[], None]

    def __init__(
        self,
        target_class_index: int,
        target_minimum_confidence: float,
        target_minimum_coverage: float,
        detection_temporal_filters: list[PresenceTemporalFilter],
        undetection_temporal_filter: PresenceTemporalFilter,
        annotator: BaseAnnotator,
        pre_recorder: PreRecorder,
        incident_recorder: IncidentRecorder | None,
        on_detected: Callable[[list[Detection]], None],
        on_not_detected: Callable[[], None],
        show: bool = False,
    ):
        super().__init__(
            name="Detecção de Fogo Direta",
            annotator=annotator,
            on_detected=on_detected,
            on_not_detected=on_not_detected,
            show=show,
        )

        self.target_class_index = target_class_index
        self.target_minimum_confidence = target_minimum_confidence
        self.target_minimum_coverage = target_minimum_coverage
        self.detection_temporal_filters = detection_temporal_filters
        self.undetection_temporal_filter = undetection_temporal_filter
        self.pre_recorder = pre_recorder
        self.incident_recorder = incident_recorder

    def assimilate(self, frame: MatLike, detections: list[Detection]) -> bool:
        detections = list(
            filter(lambda detection: detection.confidence >= self.target_minimum_confidence, detections)
        )
        
        self.pre_recorder.write(frame, detections)

        if self.incident_recorder is not None and self.incident_recorder.is_recording:
            self.incident_recorder.write(frame, detections)

        target_object_detections = list(
            filter(
                lambda row: (
                    row.class_index == self.target_class_index
                    and row.confidence >= self.target_minimum_confidence
                ),
                detections,
            )
        )

        is_object_in_frame = len(target_object_detections) > 0

        total_target_object_coverage = sum(
            row.mask_coverage for row in target_object_detections
        )
        object_has_minimum_coverage = (
            total_target_object_coverage >= self.target_minimum_coverage
        )

        for temporal_filter in self.detection_temporal_filters:
            temporal_filter.append(is_object_in_frame and object_has_minimum_coverage)

        self.undetection_temporal_filter.append(
            is_object_in_frame and object_has_minimum_coverage
        )

        is_object_consistently_detected = any(
            tf.is_full() and tf.validate() for tf in self.detection_temporal_filters
        )

        is_object_consistently_undetected = (
            self.undetection_temporal_filter.is_full()
            and not self.undetection_temporal_filter.validate()
        )

        # TODO: joga isso aqui fora
        font_scale = max(0.4, frame.shape[1] / 1200)
        font_thickness = max(1, int(font_scale * 3))
        if self.is_object_currently_detected:
            cv2.putText(
                frame,
                "Incêndio Detectado",
                org=(5, 10),
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=font_scale,
                color=(0, 0, 255),
                thickness=font_thickness,
            )

        if not self.is_object_currently_detected and is_object_consistently_detected:
            self.is_object_currently_detected = True
            self.undetection_temporal_filter.clear()

            if (
                self.incident_recorder is not None
                and not self.incident_recorder.is_recording
            ):
                self.incident_recorder.begin(
                    filename=datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                )

            if self.is_reactive: self.on_detected(detections)
        elif self.is_object_currently_detected and is_object_consistently_undetected:
            self.is_object_currently_detected = False

            for temporal_filter in self.detection_temporal_filters:
                temporal_filter.clear()

            if (
                self.incident_recorder is not None
                and self.incident_recorder.is_recording
            ):
                self.incident_recorder.close()

            if self.is_reactive: self.on_not_detected()

        if self.annotator is not None:
            return self.annotator.annotate(frame, detections)

        return frame

    def reset(self):
        if self.pre_recorder is not None:
            self.pre_recorder.clear()

        if self.incident_recorder is not None:
            self.incident_recorder.close()

        for tf in self.detection_temporal_filters:
            tf.clear()

        self.is_object_currently_detected = False
