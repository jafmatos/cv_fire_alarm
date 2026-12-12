from api.config import settings
from pathlib import Path


class MonitoringSessionLogReader:
    def read_dir(self, save_dir: Path | str) -> list[Path]:
        dir = Path(save_dir)
        files = dir.glob(f"*.{settings.LOGS_FILE_EXTENSION}")

        return list(files)

    def read_file(self, file_path: Path | str) -> str:
        file_path = Path(file_path)

        return file_path.read_text(encoding="utf-8")


monitoring_session_log_reader = MonitoringSessionLogReader()


def get_monitoring_session_log_reader() -> MonitoringSessionLogReader:
    return monitoring_session_log_reader