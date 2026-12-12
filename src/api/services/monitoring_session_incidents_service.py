from pathlib import Path
from typing import Annotated

from fastapi import Depends, status
from fastapi.responses import FileResponse

from api.config import settings
from api.dependencies.get_monitoring_session_incident_reader import (
    MonitoringSessionIncidentReader,
    get_monitoring_session_incident_reader,
)
from api.exceptions.monitoring_session_exceptions import (
    MonitoringSessionIncidentFileNotFoundException,
    MonitoringSessionNotFoundException,
)
from api.repositories.monitoring_session_repository import (
    MonitoringSessionRepository,
    get_monitoring_session_repository,
)
from api.schema.monitoring_session_parameters_schema import (
    MonitoringSessionParametersSchema,
)


class MonitoringSessionIncidentsService:
    monitoring_session_incident_reader: MonitoringSessionIncidentReader

    def __init__(
        self,
        monitoring_session_repository: MonitoringSessionRepository,
        monitoring_session_incident_reader: MonitoringSessionIncidentReader,
    ):
        self.monitoring_session_repository = monitoring_session_repository
        self.monitoring_session_incident_reader = monitoring_session_incident_reader

    def _iterfile(self, file_path: str):
        with open(file_path, mode="rb") as file_like:
            while chunk := file_like.read(1024 * 1024):
                yield chunk

    def _parse_range_header(self, range_header: str, file_size: int):
        if not range_header:
            return 0, file_size - 1
            
        range_str = range_header.strip().split("=")[-1]
        start_str, end_str = range_str.split("-")
        start = int(start_str) if start_str else 0
        end = int(end_str) if end_str else file_size - 1

        return start, end

    def get_incident_filenames(self, session_id: str):
        monitoring_session = self.monitoring_session_repository.get_by_id(session_id)

        if monitoring_session is None:
            raise MonitoringSessionNotFoundException()

        parameters = MonitoringSessionParametersSchema(**monitoring_session.parameters)
        incident_paths = self.monitoring_session_incident_reader.read_dir(
            Path(parameters.INCIDENTS_DIR) / monitoring_session.id
        )
        incident_filenames = [path.name for path in incident_paths]
        incident_filenames.sort()
        incident_filenames.reverse()

        return {"filenames": incident_filenames}

    def stream_incident_video(self, session_id: str, filename: str, range_header: str):
        monitoring_session = self.monitoring_session_repository.get_by_id(session_id)

        if monitoring_session is None:
            raise MonitoringSessionNotFoundException()

        parameters = MonitoringSessionParametersSchema(**monitoring_session.parameters)
        incident_file_path = (
            Path(parameters.INCIDENTS_DIR) / str(monitoring_session.id) / filename
        )

        if not incident_file_path.exists():
            raise MonitoringSessionIncidentFileNotFoundException()

        return FileResponse(status_code=status.HTTP_206_PARTIAL_CONTENT, path=incident_file_path,media_type=f"video/{settings.INCIDENTS_VIDEO_CODEC}", filename=filename)


def get_monitoring_incidents_service(
    monitoring_session_repository: Annotated[
        MonitoringSessionRepository, Depends(get_monitoring_session_repository)
    ],
    monitoring_session_incident_reader: Annotated[
        MonitoringSessionIncidentReader, Depends(get_monitoring_session_incident_reader)
    ],
):
    return MonitoringSessionIncidentsService(
        monitoring_session_repository=monitoring_session_repository,
        monitoring_session_incident_reader=monitoring_session_incident_reader,
    )
