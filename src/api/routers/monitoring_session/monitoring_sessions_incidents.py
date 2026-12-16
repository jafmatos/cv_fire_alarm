from api.security import validate_basic
from typing import Annotated

from fastapi import APIRouter, Depends, Header, Path

from api.services.monitoring_session_incidents_service import (
    MonitoringSessionIncidentsService,
    get_monitoring_incidents_service,
)

monitoring_sessions_incidents_router = APIRouter(
    prefix="/monitoring/sessions/incidents",
    tags=["Incidentes das Sessões de Monitoramento"],
    dependencies=[Depends(validate_basic)],
)


@monitoring_sessions_incidents_router.get("/{session_id}")
def get_all_incidents(
    monitoring_session_incidents_service: Annotated[
        MonitoringSessionIncidentsService, Depends(get_monitoring_incidents_service)
    ],
    session_id: str = Path(..., description="Identificador da sessão de monitoramento"),
):
    return monitoring_session_incidents_service.get_incident_filenames(
        session_id=session_id
    )


@monitoring_sessions_incidents_router.get("/{session_id}/{filename}")
def stream_incident_video(
    monitoring_session_incidents_service: Annotated[
        MonitoringSessionIncidentsService, Depends(get_monitoring_incidents_service)
    ],
    session_id: str = Path(..., description="Identificador da sessão de monitoramento"),
    filename: str = Path(..., description="Nome do arquivo de incidente"),
    range_header: str = Header(None, alias="range"),
):
    return monitoring_session_incidents_service.stream_incident_video(
        session_id=session_id, filename=filename, range_header=range_header
    )
