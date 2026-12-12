from fastapi import APIRouter, Depends, Query, Path

from api.schema.start_monitoring_params_schema import StartMonitoringParamsSchema
from api.services.monitoring_service import MonitoringService, get_monitoring_service

monitoring_router = APIRouter(prefix="/monitoring", tags=["Monitoramento"])


@monitoring_router.get("/sessions")
def get_monitoring_sessions(monitoring_service: MonitoringService = Depends(get_monitoring_service)):
    return monitoring_service.get_sessions()


@monitoring_router.post("/sessions/create")
def create_monitoring_session(params: StartMonitoringParamsSchema, start: bool = Query(False, description="Iniciar sessão de monitoramento automaticamente"), monitoring_service: MonitoringService = Depends(get_monitoring_service)):
    return monitoring_service.create_session(params=params, start=start)


@monitoring_router.patch("/sessions/pause/{session_id}")
def pause_monitoring_session(session_id: str = Path(..., description="Identificador da sessão de monitoramento"), monitoring_service: MonitoringService = Depends(get_monitoring_service)):
    return monitoring_service.pause_session(session_id=session_id)


@monitoring_router.patch("/sessions/start/{session_id}")
def start_monitoring_session(session_id: str = Path(..., description="Identificador da sessão de monitoramento"), monitoring_service: MonitoringService = Depends(get_monitoring_service)):
    return monitoring_service.start_session(session_id=session_id)


@monitoring_router.patch("/sessions/update/{session_id}")
def update_monitoring_session(params: StartMonitoringParamsSchema, session_id: str = Path(..., description="Identificador da sessão de monitoramento"), monitoring_service: MonitoringService = Depends(get_monitoring_service)):
    return monitoring_service.update_session(session_id=session_id, params=params)


@monitoring_router.delete("/sessions/remove/{session_id}")
def remove_monitoring_session(session_id: str = Path(..., description="Identificador da sessão de monitoramento"), monitoring_service: MonitoringService = Depends(get_monitoring_service)):
    return monitoring_service.remove_session(session_id=session_id)

