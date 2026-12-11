from api.schema.start_monitoring_settings import StartMonitoringParamsSchema
from sentinel.monitoring import init
from fastapi import APIRouter, BackgroundTasks

monitoring_router = APIRouter(prefix="/monitoring", tags=["Monitoramento"])

@monitoring_router.post("/start")
def start_monitoring(params: StartMonitoringParamsSchema, background_tasks: BackgroundTasks):
    background_tasks.add_task(init, params)

    return {
        "message": "Monitoring started"
    }

@monitoring_router.post("/stop")
def stop_monitoring():
    return {
        "message": "im not implemented"
    }
