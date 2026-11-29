from detection.sentinel.config import config
from detection.sentinel.annotators.base_annotator import BaseAnnotator
from detection.sentinel.frame_processor import Detection
from cv2.typing import MatLike
import cv2

class FireAnnotator(BaseAnnotator):
    def annotate(self, frame: MatLike, detections: list[Detection]) -> MatLike:
        frame = frame.copy()
        
        for det in detections:
            if det.class_index != config.FIRE_CLASS_INDEX:
                continue
            
            x, y, w, h = det.box

            color = (255, 165, 0)

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                frame,
                f"{det.class_name}: {det.confidence:.2f}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                color,
                2,
            )

            mask_overlay = frame.copy()
            color = (255, 0, 0)
            mask_overlay[det.mask.astype(bool)] = color

            alpha = 0.4
            frame = cv2.addWeighted(
                mask_overlay, alpha, frame, 1 - alpha, 0
            )
        
        return frame