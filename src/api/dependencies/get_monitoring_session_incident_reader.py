from pathlib import Path

from api.config import settings


class MonitoringSessionIncidentReader:
    def read_dir(self, save_dir: Path | str) -> list[Path]:
        dir = Path(save_dir)
        files = dir.glob(f"*.{settings.INCIDENTS_FILE_EXTENSION}")

        return list(files)

    def get_file_size(self, file_path: Path | str) -> int:
        file_path = Path(file_path)
        
        return file_path.stat().st_size


monitoring_session_incident_reader = MonitoringSessionIncidentReader()


def get_monitoring_session_incident_reader() -> MonitoringSessionIncidentReader:
    return monitoring_session_incident_reader