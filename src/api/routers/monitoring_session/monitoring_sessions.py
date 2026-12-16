from typing import Annotated

from fastapi import APIRouter, Depends, Path

from api.schema.create_monitoring_session import CreateMonitoringSessionSchema
from api.security import validate_basic
from api.services.monitoring_session_service import (
    MonitoringSessionService,
    get_monitoring_session_service,
)

monitoring_session_router = APIRouter(
    prefix="/monitoring/sessions", 
    tags=["Configuração das Sessões de Monitoramento"],
    dependencies=[Depends(validate_basic)]
)


@monitoring_session_router.get("/")
def get_monitoring_sessions(
    monitoring_session_service: Annotated[
        MonitoringSessionService, Depends(get_monitoring_session_service)
    ],
):
    return monitoring_session_service.get_all()


@monitoring_session_router.post("/create")
def create_monitoring_session(
    data: CreateMonitoringSessionSchema,
    monitoring_session_service: Annotated[
        MonitoringSessionService, Depends(get_monitoring_session_service)
    ],
):
    return monitoring_session_service.create(data=data)


@monitoring_session_router.patch("/update/{session_id}")
def update_monitoring_session(
    data: CreateMonitoringSessionSchema,
    monitoring_session_service: Annotated[
        MonitoringSessionService, Depends(get_monitoring_session_service)
    ],
    session_id: str = Path(..., description="Identificador da sessão de monitoramento"),
):
    return monitoring_session_service.update(session_id=session_id, data=data)


@monitoring_session_router.delete("/remove/{session_id}")
def remove_monitoring_session(
    monitoring_session_service: Annotated[
        MonitoringSessionService, Depends(get_monitoring_session_service)
    ],
    session_id: str = Path(..., description="Identificador da sessão de monitoramento"),
):
    return monitoring_session_service.remove(session_id=session_id)
