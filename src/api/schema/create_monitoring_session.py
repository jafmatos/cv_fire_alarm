from pydantic import BaseModel, Field

from api.schema.monitoring_session_params_schema import MonitoringSessionParamsSchema


class CreateMonitoringSessionSchema(BaseModel):
    label: str = Field(description="Título da sessão de monitoramento")
    parameters: MonitoringSessionParamsSchema = Field(description="Parâmetros da sessão de monitoramento")
