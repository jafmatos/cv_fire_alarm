from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Path

from api.security import validate_basic
from api.services.monitoring_session_runtime_service import (
    MonitoringSessionRuntimeService,
    get_monitoring_session_runtime_service,
)

monitoring_session_runtime_router = APIRouter(
    prefix="/monitoring/sessions/runtime",
    tags=["Execução das Sessões de Monitoramento"],
    dependencies=[Depends(validate_basic)],
)


@monitoring_session_runtime_router.get("/")
def get_monitoring_sessions(
    monitoring_service: Annotated[
        MonitoringSessionRuntimeService, Depends(get_monitoring_session_runtime_service)
    ],
):
    return monitoring_service.get_all()


@monitoring_session_runtime_router.patch("/start/{session_id}")
def start_monitoring_session(
    monitoring_service: Annotated[
        MonitoringSessionRuntimeService, Depends(get_monitoring_session_runtime_service)
    ],
    session_id: str = Path(..., description="Identificador da sessão de monitoramento"),
):
    return monitoring_service.start(session_id=session_id)


@monitoring_session_runtime_router.patch("/pause/{session_id}")
def pause_monitoring_session(
    monitoring_service: Annotated[
        MonitoringSessionRuntimeService, Depends(get_monitoring_session_runtime_service)
    ],
    session_id: str = Path(..., description="Identificador da sessão de monitoramento"),
):
    return monitoring_service.stop(session_id=session_id)


@monitoring_session_runtime_router.patch("/restart/{session_id}")
def restart_monitoring_session(
    monitoring_service: Annotated[
        MonitoringSessionRuntimeService, Depends(get_monitoring_session_runtime_service)
    ],
    session_id: str = Path(..., description="Identificador da sessão de monitoramento"),
):
    return monitoring_service.restart(session_id=session_id)


@monitoring_session_runtime_router.get("/stream/{session_id}/{stream_target}")
def stream_monitoring_session_video(
    monitoring_service: Annotated[
        MonitoringSessionRuntimeService, Depends(get_monitoring_session_runtime_service)
    ],
    session_id: str = Path(..., description="Identificador da sessão de monitoramento"),
    stream_target: Literal["fire", "smoke"] = Path(
        ..., description="Visão anotada do evaluator (fire ou smoke)"
    ),
):
    return monitoring_service.stream_video(
        session_id=session_id,
        stream_target=stream_target,
    )
