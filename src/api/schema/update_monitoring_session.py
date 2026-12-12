from pydantic import BaseModel, Field

from api.schema.monitoring_session_params_schema import MonitoringSessionParamsSchema


class UpdateMonitoringSessionSchema(BaseModel):
    label: str | None = Field(description="Título da sessão de monitoramento", default=None)
    params: MonitoringSessionParamsSchema = Field(description="Parâmetros da sessão de monitoramento", default=None)
