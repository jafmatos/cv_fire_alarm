from sentinel import logger
import traceback
from datetime import datetime, timedelta
from pathlib import Path

import cv2
from cv2 import VideoWriter
from cv2.typing import MatLike

from sentinel.annotators.base_annotator import BaseAnnotator
from sentinel.frame_processor import Detection
from sentinel.recording.pre_recorder import PreRecorder


class VideoWriterNonInitializedError(RuntimeError):
    def __init__(self):
        super().__init__("Gravador de vídeo não inicializado.")


class IncidentRecorder:
    save_dir: Path
    max_days_age: int
    max_occurrences: int | None = None
    frames_per_second: int
    frame_width: int
    frame_height: int
    file_extension: str
    video_codec: str
    video_writer: VideoWriter | None = None
    pre_recorder: PreRecorder | None = None
    annotator: BaseAnnotator | None = None
    is_recording: bool = False
    _last_cleanup_date = None

    def __init__(
        self,
        save_dir: Path | str,
        max_days_age: int,
        frames_per_second: int,
        frame_width: int,
        frame_height: int,
        file_extension: str,
        video_codec: str,
        max_occurrences: int | None = None,
        pre_recorder: PreRecorder | None = None,
        annotator: BaseAnnotator | None = None,
    ):
        self.save_dir = Path(save_dir)
        self.max_days_age = max_days_age
        self.max_occurrences = max_occurrences
        self.frames_per_second = frames_per_second
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.file_extension = file_extension
        self.video_codec = video_codec    
        self.pre_recorder = pre_recorder
        self.annotator = annotator

    def _before(self):
        now_date = datetime.now().date()

        if self._last_cleanup_date is not None and now_date <= self._last_cleanup_date:
            return

        incident_video_files = list(
            self.save_dir.glob(f"*.{self.file_extension}")
        )
        incident_video_files.sort()
        incident_video_files.reverse()

        self._last_cleanup_date = now_date

        x_days_ago = now_date - timedelta(days=self.max_days_age)
        oldest_allowed_filename = f"{x_days_ago}.{self.file_extension}"

        for index, video_file in enumerate(incident_video_files):
            if video_file.name >= oldest_allowed_filename and (
                self.max_occurrences is None or index < self.max_occurrences
            ):
                continue

            try:
                video_file.unlink(missing_ok=True)

            except Exception as exception:
                print(
                    f"Erro ao verificar validade dos arquivos de logs: {traceback.format_exc()}"
                )

    def begin(self, filename: str):
        self._before()

        if not self.save_dir.exists():
            self.save_dir.mkdir(parents=True, exist_ok=True)

        save_path = self.save_dir / f"{filename}.{self.file_extension}"
        fourcc = cv2.VideoWriter.fourcc(*f"{self.video_codec}")

        self.video_writer = cv2.VideoWriter(
            filename=save_path,
            fourcc=fourcc,
            fps=self.frames_per_second,
            frameSize=(self.frame_width, self.frame_height),
        )
        self.is_recording = True

        if self.pre_recorder is not None:
            for frame, detections in self.pre_recorder.get_frames():
                self.write(frame, detections)

    def write(self, frame: MatLike, detections: list[Detection] | None = None):
        if self.video_writer is None:
            raise VideoWriterNonInitializedError()

        if detections is not None and self.annotator is not None:
            frame = self.annotator.annotate(frame, detections)

        if frame.shape[1] != self.frame_width or frame.shape[0] != self.frame_height:
            frame = cv2.resize(frame, (self.frame_width, self.frame_height))

        self.video_writer.write(frame)

    def close(self):
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None

        self.is_recording = False
