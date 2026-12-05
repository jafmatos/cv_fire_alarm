from collections.abc import Callable
from datetime import datetime

import cv2
from cv2.typing import MatLike

from detection.sentinel.annotators.base_annotator import BaseAnnotator
from detection.sentinel.detection_evaluators.base_detection_evaluator import (
    BaseDetectionEvaluator,
)
from detection.sentinel.frame_processor import Detection
from detection.sentinel.recording.incident_recorder import IncidentRecorder
from detection.sentinel.recording.pre_recorder import PreRecorder
from detection.sentinel.temporal_filters.linear_regression_temporal_filter import (
    LinearRegressionTemporalFilter,
)
from detection.sentinel.tracking.base_tracker import BaseTracker
from detection.sentinel.tracking.ios_tracker import IOSTracker


class SpreadingSmokeDetectionEvaluator(BaseDetectionEvaluator):
    pre_recorder: PreRecorder | None
    incident_recorder: IncidentRecorder | None
    tracker: BaseTracker
    temporal_filters: list[LinearRegressionTemporalFilter]

    on_detected: Callable[[list[Detection]], None]
    on_not_detected: Callable[[], None]

    is_object_currently_detected: bool = False
    consistently_detected_track_ids: set[str]

    def __init__(
        self,
        target_class_index: int,
        target_minimum_coverage: float,
        tracker: IOSTracker,
        temporal_filters: list[LinearRegressionTemporalFilter],
        annotator: BaseAnnotator,
        pre_recorder: PreRecorder,
        incident_recorder: IncidentRecorder | None,
        on_detected: Callable[[list[Detection]], None],
        on_not_detected: Callable[[], None],
        show: bool = False,
    ):
        super().__init__(
            name="Detecção de Fogo por Fumaça",
            annotator=annotator,
            on_detected=on_detected,
            on_not_detected=on_not_detected,
            show=show,
        )

        self.target_class_index = target_class_index
        self.target_minimum_coverage = target_minimum_coverage
        self.pre_recorder = pre_recorder
        self.incident_recorder = incident_recorder
        self.tracker = tracker
        self.temporal_filters = temporal_filters

        self.consistently_detected_track_ids = set()

    def assimilate(self, frame: MatLike, detections: list[Detection]) -> MatLike:
        detections = [detection for detection in detections if detection.class_index == self.target_class_index]
        detections = self.tracker.update(detections)

        self.pre_recorder.write(frame, detections)

        if self.incident_recorder is not None and self.incident_recorder.is_recording:
            self.incident_recorder.write(frame, detections)

        track_ids = self.tracker.get_current_track_ids()
        is_object_consistently_detected = False

        self.consistently_detected_track_ids.intersection_update(track_ids)

        for temporal_filter in self.temporal_filters:
            identifiers = temporal_filter.get_identifiers()

            for id in identifiers:
                if id not in track_ids:
                    temporal_filter.remove(id)

            for index, track_id in enumerate(track_ids):
                # TODO: joga isso aqui fora
                font_scale = max(0.4, frame.shape[1] / 1200)
                font_thickness = max(1, int(font_scale * 1.8))
                slope = temporal_filter._slope(track_id)
                slope = slope if slope is not None else 0

                cv2.putText(
                    frame,
                    f"{track_id}",
                    org=(100, 200 + 50 * index),
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=font_scale,
                    color=(0, 110, 255),
                    thickness=font_thickness,
                )
                #############################

                matching_detections = [
                    detection for detection in detections if detection.id == track_id
                ]
                detection = (
                    matching_detections[0] if len(matching_detections) > 0 else None
                )

                if detection is None:
                    temporal_filter.append(
                        id=track_id,
                        value=temporal_filter._median(track_id),
                    )
                else:
                    value = temporal_filter.from_getter(frame, detection)

                    if value is None:
                        temporal_filter.append(
                            id=track_id,
                            value=temporal_filter._median(track_id),
                        )
                    else:
                        temporal_filter.append(
                            id=track_id,
                            value=value,
                        )

                if temporal_filter.is_full(track_id) and temporal_filter.validate(
                    track_id
                ):
                    is_object_consistently_detected = True

                    self.consistently_detected_track_ids.add(track_id)

        # TODO: joga isso aqui fora
        font_scale = max(0.4, frame.shape[1] / 1200)
        font_thickness = max(1, int(font_scale * 1.8))
        if self.is_object_currently_detected:
            cv2.putText(
                frame,
                f"Incêndio Detectado: {str(self.consistently_detected_track_ids)}",
                org=(100, 150),
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=font_scale,
                color=(0, 0, 255),
                thickness=font_thickness,
            )

        if not self.is_object_currently_detected and is_object_consistently_detected:
            self.is_object_currently_detected = True

            if (
                self.incident_recorder is not None
                and not self.incident_recorder.is_recording
            ):
                self.incident_recorder.begin(
                    filename=datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                )

            if self.is_reactive: self.on_detected(detections)

        if (
            self.is_object_currently_detected
            and len(self.consistently_detected_track_ids) == 0
        ):
            self.is_object_currently_detected = False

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

        for tf in self.temporal_filters:
            tf.clear()

        self.is_object_currently_detected = False
        self.consistently_detected_track_ids.clear()
        self.tracker.reset()
