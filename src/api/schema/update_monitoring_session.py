from pydantic import BaseModel, Field

from api.schema.monitoring_session_parameters_schema import (
    MonitoringSessionParametersSchema,
)


class UpdateMonitoringSessionSchema(BaseModel):
    label: str | None = Field(
        description="Título da sessão de monitoramento", default=None
    )
    params: MonitoringSessionParametersSchema = Field(
        description="Parâmetros da sessão de monitoramento", default=None
    )
