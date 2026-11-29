import numpy as np
import supervision
from trackers import ByteTrackTracker

from detection.sentinel.frame_processor import Detection


class ByteTracker:
    tracker: ByteTrackTracker

    def __init__(
        self,
        lost_track_buffer: int,
        frames_per_second: int,
        track_activation_threshold: float,
        minimum_consecutive_frames: int,
        minimum_iou_threshold: float,
        high_conf_det_threshold: float,
    ):
        self.tracker = ByteTrackTracker(
            lost_track_buffer=lost_track_buffer,
            frame_rate=frames_per_second,
            track_activation_threshold=track_activation_threshold,
            minimum_consecutive_frames=minimum_consecutive_frames,
            minimum_iou_threshold=minimum_iou_threshold,
            high_conf_det_threshold=high_conf_det_threshold,
        )

    def _detections_to_supervision(self, detections: list[Detection]):
        if len(detections) == 0:
            return supervision.Detections.empty()

        xyxy = np.array(
            [
                [
                    detection.box[0],
                    detection.box[1],
                    detection.box[0] + detection.box[2],
                    detection.box[1] + detection.box[3],
                ]
                for detection in detections
            ],
            dtype=np.float32,
        )
        confidences = np.array(
            [detection.confidence for detection in detections], dtype=np.float32
        )
        class_idxs = np.array([detection.class_index for detection in detections], dtype=int)

        return supervision.Detections(
            xyxy=xyxy, confidence=confidences, class_id=class_idxs, data={"orig_idx": np.arange(len(detections))}
        )

    def update(self, detections: list[Detection]):
        results_with_id = self.tracker.update(self._detections_to_supervision(detections))

        if len(detections) == 0:
            return detections

        tracker_ids_arange = results_with_id.data["orig_idx"]
        tracker_ids = results_with_id.tracker_id

        for index, id in enumerate(tracker_ids):
            detections[tracker_ids_arange[index]].id = str(id) if id != -1 else None

        return detections

    def get_current_track_ids(self) -> list[str]:
        return [str(tracklet.tracker_id if tracklet.tracker_id != -1 else "") for tracklet in self.tracker.tracks]


    def reset(self):
        self.tracker.reset()