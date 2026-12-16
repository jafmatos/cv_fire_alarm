from pydantic import BaseModel, Field

from api.schema.monitoring_session_parameters_schema import (
    MonitoringSessionParametersSchema,
)


class UpdateMonitoringSessionSchema(BaseModel):
    label: str | None = Field(
        description="Título da sessão de monitoramento", default=None
    )
    start_on_boot: bool | None = Field(description="Iniciar sessão automaticamente ao iniciar a API")
    params: MonitoringSessionParametersSchema = Field(
        description="Parâmetros da sessão de monitoramento", default=None
    )
