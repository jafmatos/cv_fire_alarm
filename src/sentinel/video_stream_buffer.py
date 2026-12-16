import threading
from collections.abc import Iterator

import cv2
from cv2.typing import MatLike


class VideoStreamBuffer:
    def __init__(self):
        self._condition = threading.Condition()
        self._latest_frame: MatLike | None = None
        self._frame_id: int = 0

    def publish(self, frame: MatLike) -> None:
        with self._condition:
            self._latest_frame = frame
            self._frame_id += 1
            self._condition.notify_all()

    def stream_mjpeg(self, is_stopped_event: threading.Event) -> Iterator[bytes]:
        last_id = 0

        while not is_stopped_event.is_set():
            with self._condition:
                self._condition.wait_for(
                    lambda: self._frame_id != last_id or is_stopped_event.is_set(),
                    timeout=1.0,
                )

                if is_stopped_event.is_set():
                    break

                if self._latest_frame is None or self._frame_id == last_id:
                    continue

                frame = self._latest_frame
                last_id = self._frame_id

            ok, encoded = cv2.imencode(".jpg", frame)
            
            if not ok:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + encoded.tobytes()
                + b"\r\n"
            )
