from pathlib import Path

import cv2
from cv2 import VideoWriter
from cv2.typing import MatLike

from detection.sentinel.annotators.base_annotator import BaseAnnotator
from detection.sentinel.frame_processor import Detection
from detection.sentinel.recording.pre_recorder import PreRecorder


class VideoWriterNonInitializedError(RuntimeError):
    def __init__(self):
        super().__init__("Gravador de vídeo não inicializado.")


class IncidentRecorder:
    save_dir: Path
    video_writer: VideoWriter | None = None
    is_recording: bool = False
    pre_recorder: PreRecorder
    annotator: BaseAnnotator | None = None

    def __init__(self, save_dir: Path | str, frames_per_second: int, frame_width: int, frame_height: int, pre_recorder: PreRecorder, annotator: BaseAnnotator | None = None):
        self.save_dir = Path(save_dir)
        self.frames_per_second = frames_per_second
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.pre_recorder = pre_recorder
        self.annotator = annotator

    def begin(self, filename: str):
        if not self.save_dir.exists():
            self.save_dir.mkdir(parents=True, exist_ok=True)

        save_path = self.save_dir / f"{filename}.avi"
        fourcc = cv2.VideoWriter.fourcc("X", "V", "I", "D")

        self.video_writer = cv2.VideoWriter(filename=save_path,fourcc=fourcc, fps=self.frames_per_second, frameSize=(self.frame_width, self.frame_height))
        self.is_recording = True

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