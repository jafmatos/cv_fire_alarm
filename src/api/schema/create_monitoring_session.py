from pydantic import BaseModel, Field

from api.schema.monitoring_session_parameters_schema import (
    MonitoringSessionParametersSchema,
)


class CreateMonitoringSessionSchema(BaseModel):
    label: str = Field(description="Título da sessão de monitoramento")
    start_on_boot: bool = Field(description="Iniciar sessão automaticamente ao iniciar a API", default=True)
    parameters: MonitoringSessionParametersSchema = Field(
        description="Parâmetros da sessão de monitoramento"
    )
