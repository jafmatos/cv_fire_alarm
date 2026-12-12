from pydantic import BaseModel, Field

from api.schema.monitoring_session_parameters_schema import (
    MonitoringSessionParametersSchema,
)


class CreateMonitoringSessionSchema(BaseModel):
    label: str = Field(description="Título da sessão de monitoramento")
    parameters: MonitoringSessionParametersSchema = Field(
        description="Parâmetros da sessão de monitoramento"
    )
