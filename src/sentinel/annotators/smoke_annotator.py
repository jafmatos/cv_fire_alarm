import cv2
import numpy as np
from cv2.typing import MatLike

from sentinel.annotators.base_annotator import BaseAnnotator
from sentinel.frame_processor import Detection


class SmokeAnnotator(BaseAnnotator):
    target_class_index: int

    def __init__(self, target_class_index: int):
        self.target_class_index = target_class_index

    def annotate(self, frame: MatLike, detections: list[Detection]) -> MatLike:
        frame = frame.copy()

        for detection in detections:
            if detection.class_index != self.target_class_index:
                continue
            
            x, y, w, h = detection.box

            box_color = (0, 165, 0)
            text_color = (0, 0, 255)
            centroid_line_color = (255, 0, 0)
            mask_fill_color = (0, 255, 0)
            mask_alpha = 0.4

            font_scale = max(0.4, frame.shape[1] / 1200)
            font_thickness = max(1, int(font_scale * 1.8))
            line_thickness = max(1, round(frame.shape[1] / 450))

            text_content = f"{detection.class_name}: {detection.confidence:.2f}"

            if detection.id is not None:
                text_content = f"{detection.id}: {text_content}"

            cv2.rectangle(frame, pt1=(x, y), pt2=(x + w, y + h), color=box_color, thickness=line_thickness)
            cv2.putText(
                frame,
                text=text_content,
                org=(x, y - line_thickness),
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=font_scale,
                color=text_color,
                thickness=font_thickness,
            )

            mask_overlay = frame.copy()
            mask_overlay[detection.mask.astype(bool)] = mask_fill_color

            frame = cv2.addWeighted(
                mask_overlay, mask_alpha, frame, 1 - mask_alpha, 0
            )

            moments = cv2.moments(detection.mask.astype(np.uint8))

            if detection.id is not None and moments["m00"] != 0:
                centroid_x = int(moments["m10"] / moments["m00"])
                centroid_y = int(moments["m01"] / moments["m00"])

                cv2.line(frame, pt1=(0, centroid_y), pt2=(frame.shape[1], centroid_y), color=centroid_line_color, thickness=line_thickness)
                cv2.line(frame, pt1=(centroid_x, 0), pt2=(centroid_x, frame.shape[0]), color=centroid_line_color, thickness=line_thickness)
        
        return frame