from typing import Annotated

from fastapi import APIRouter, Depends, Path

from api.security import validate_basic
from api.services.monitoring_session_logs_service import (
    MonitoringSessionLogsService,
    get_monitoring_logs_service,
)

monitoring_sessions_logs_router = APIRouter(
    prefix="/monitoring/sessions/logs",
    tags=["Logs das Sessões de Monitoramento"],
    dependencies=[Depends(validate_basic)],
)


@monitoring_sessions_logs_router.get("/{session_id}")
def get_all_logs(
    monitoring_session_logs_service: Annotated[
        MonitoringSessionLogsService, Depends(get_monitoring_logs_service)
    ],
    session_id: str = Path(..., description="Identificador da sessão de monitoramento"),
):
    return monitoring_session_logs_service.get_log_filenames(session_id=session_id)


@monitoring_sessions_logs_router.get("/{session_id}/{filename}")
def get_log_file_content(
    monitoring_session_logs_service: Annotated[
        MonitoringSessionLogsService, Depends(get_monitoring_logs_service)
    ],
    session_id: str = Path(..., description="Identificador da sessão de monitoramento"),
    filename: str = Path(..., description="Nome do arquivo de logs"),
):
    return monitoring_session_logs_service.get_log_file_contents(
        session_id=session_id, filename=filename
    )
