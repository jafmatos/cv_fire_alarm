from pathlib import Path
from typing import Annotated

from fastapi import Depends
from fastapi.responses import FileResponse

from api.dependencies.get_monitoring_session_log_reader import (
    MonitoringSessionLogReader,
    get_monitoring_session_log_reader,
)
from api.exceptions.monitoring_session_exceptions import (
    MonitoringSessionLogFileNotFoundException,
    MonitoringSessionNotFoundException,
)
from api.repositories.monitoring_session_repository import (
    MonitoringSessionRepository,
    get_monitoring_session_repository,
)
from api.schema.monitoring_session_parameters_schema import (
    MonitoringSessionParametersSchema,
)


class MonitoringSessionLogsService:
    monitoring_session_log_reader: MonitoringSessionLogReader

    def __init__(
        self,
        monitoring_session_repository: MonitoringSessionRepository,
        monitoring_session_log_reader: MonitoringSessionLogReader,
    ):
        self.monitoring_session_repository = monitoring_session_repository
        self.monitoring_session_log_reader = monitoring_session_log_reader

    def get_log_filenames(self, session_id: str):
        monitoring_session = self.monitoring_session_repository.get_by_id(session_id)

        if monitoring_session is None:
            raise MonitoringSessionNotFoundException()

        parameters = MonitoringSessionParametersSchema(**monitoring_session.parameters)
        log_paths = self.monitoring_session_log_reader.read_dir(
            Path(parameters.LOGS_DIR) / monitoring_session.id
        )
        log_filenames = [path.name for path in log_paths]
        log_filenames.sort()
        log_filenames.reverse()

        return {"filenames": log_filenames}

    def get_log_file_contents(self, session_id: str, filename: str):
        monitoring_session = self.monitoring_session_repository.get_by_id(session_id)

        if monitoring_session is None:
            raise MonitoringSessionNotFoundException()

        parameters = MonitoringSessionParametersSchema(**monitoring_session.parameters)
        log_file_path = Path(parameters.LOGS_DIR) / str(monitoring_session.id) / filename

        if not log_file_path.exists():
            raise MonitoringSessionLogFileNotFoundException()

        return FileResponse(path=log_file_path, media_type="plain/text", filename=filename)


def get_monitoring_logs_service(
    monitoring_session_repository: Annotated[
        MonitoringSessionRepository, Depends(get_monitoring_session_repository)
    ],
    monitoring_session_log_reader: Annotated[
        MonitoringSessionLogReader, Depends(get_monitoring_session_log_reader)
    ],
):
    return MonitoringSessionLogsService(
        monitoring_session_repository, monitoring_session_log_reader
    )
