import numpy as np

from detection.sentinel.frame_processor import Detection


class Tracklet:
    id: str
    most_recent_detection: Detection
    time_to_live: int

    def __init__(
        self,
        id: str,
        most_recent_detection: Detection,
        time_to_live: int,
    ):
        self.id = id
        self.most_recent_detection = most_recent_detection
        self.time_to_live = time_to_live


class IOSTracker:
    current_id = 0
    tracklets: list[Tracklet]
    minimum_ios: float
    lost_track_buffer_size: int
    track_activation_minimum_confidence: float
    minimum_box_size_factor: float

    def __init__(
        self,
        minimum_ios: float,
        lost_track_buffer_size: int,
        track_activation_minimum_confidence: float,
        minimum_box_size_factor: float,
    ):
        self.tracklets = []
        self.lost_track_buffer_size = lost_track_buffer_size
        self.track_activation_minimum_confidence = track_activation_minimum_confidence
        self.minimum_ios = minimum_ios
        self.minimum_box_size_factor = minimum_box_size_factor

    def _ios(self, box_a_cords: np.ndarray[int], box_b_cords: np.ndarray[int]) -> float:
        box_a_x1, box_a_y1, box_a_w, box_a_h = list(box_a_cords)
        box_b_x1, box_b_y1, box_b_w, box_b_h = list(box_b_cords)

        box_a_x2 = box_a_x1 + box_a_w
        box_b_x2 = box_b_x1 + box_b_w
        box_a_y2 = box_a_y1 + box_a_h
        box_b_y2 = box_b_y1 + box_b_h

        box_a_area = box_a_w * box_a_h
        box_b_area = box_b_w * box_b_h

        intersection_w = max(0, min(box_a_x2, box_b_x2) - max(box_a_x1, box_b_x1))
        intersection_h = max(0, min(box_a_y2, box_b_y2) - max(box_a_y1, box_b_y1))

        intersection_area = intersection_w * intersection_h

        smallest_box_area = min(box_a_area, box_b_area)

        if smallest_box_area <= 0:
            return 0

        ios = intersection_area / smallest_box_area

        return ios

    def _box_size_factor(
        self, box_a_cords: np.ndarray[int], box_b_cords: np.ndarray[int]
    ) -> float:
        _box_a_x, _box_a_y, box_a_w, box_a_h = list(box_a_cords)
        _box_b_x, _box_b_y, box_b_w, box_b_h = list(box_b_cords)

        box_a_area = box_a_w * box_a_h
        box_b_area = box_b_w * box_b_h

        smallest_box_area = min(box_a_area, box_b_area)
        biggest_box_area = max(box_a_area, box_b_area)

        if biggest_box_area <= 0:
            return 0

        return smallest_box_area / biggest_box_area

    def _compatibility_score(
        self, box_a_cords: np.ndarray[int], box_b_cords: np.ndarray[int]
    ) -> float:
        ios = self._ios(box_a_cords, box_b_cords)
        box_size_factor = self._box_size_factor(box_a_cords, box_b_cords)

        return ios * box_size_factor

    def update(self, detections: list[Detection]) -> list[Detection]:
        matched_detetions_indexes: list[int] = []

        for tracklet in self.tracklets:
            matching_detection_index = None
            matching_highest_compatibility_score = 0

            for detection_index, detection in enumerate(detections):
                if detection_index in matched_detetions_indexes:
                    continue

                ios = self._ios(
                    box_a_cords=tracklet.most_recent_detection.box,
                    box_b_cords=detection.box,
                )

                box_size_factor = self._box_size_factor(
                    box_a_cords=tracklet.most_recent_detection.box,
                    box_b_cords=detection.box,
                )

                compatibility_score = ios * box_size_factor

                if (
                    ios >= self.minimum_ios
                    and box_size_factor >= self.minimum_box_size_factor
                    and compatibility_score > matching_highest_compatibility_score
                ):
                    matching_detection_index = detection_index
                    matching_highest_compatibility_score = compatibility_score

            if matching_detection_index is None:
                tracklet.time_to_live -= 1

            else:
                matched_detetions_indexes.append(matching_detection_index)
                matching_detection = detections[matching_detection_index]

                if matching_detection is not None:
                    matching_detection.id = tracklet.id

                    tracklet.most_recent_detection = matching_detection
                    tracklet.time_to_live = self.lost_track_buffer_size

        self.tracklets = list(
            filter(lambda tracklet: tracklet.time_to_live > 0, self.tracklets)
        )

        detections_indexes = list(range(len(detections)))
        unmatched_detections_indexes = list(
            filter(
                lambda index: index not in matched_detetions_indexes,
                detections_indexes,
            )
        )

        for unmatched_detection_index in unmatched_detections_indexes:
            unmatched_detection: Detection = detections[unmatched_detection_index]

            if (
                unmatched_detection.confidence
                < self.track_activation_minimum_confidence
            ):
                continue

            self.tracklets.append(
                Tracklet(
                    id=self.current_id,
                    most_recent_detection=unmatched_detection,
                    time_to_live=self.lost_track_buffer_size,
                )
            )

            unmatched_detection.id = self.current_id

            self.current_id += 1

        return detections

    def get_current_track_ids(self) -> list[str]:
        return [tracklet.id for tracklet in self.tracklets]

    def reset(self) -> None:
        self.tracklets = []
        self.current_id = 0
