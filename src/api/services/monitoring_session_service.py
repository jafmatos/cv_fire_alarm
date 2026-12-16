from typing import Annotated

from fastapi import Depends

from api.dependencies.get_monitoring_session_state_manager import (
    MonitoringSessionStateManager,
    get_monitoring_session_state_manager,
)
from api.exceptions.monitoring_session_exceptions import (
    MonitoringSessionIsActiveException,
    MonitoringSessionNotFoundException,
)
from api.repositories.monitoring_session_repository import (
    MonitoringSessionRepository,
    get_monitoring_session_repository,
)
from api.schema.create_monitoring_session import (
    CreateMonitoringSessionSchema,
)
from api.schema.update_monitoring_session import UpdateMonitoringSessionSchema
from sentinel.runtime_monitoring_session import MONITORING_SESSION_STATUS


class MonitoringSessionService:
    monitoring_session_repository: MonitoringSessionRepository

    def __init__(
        self,
        monitoring_session_repository: MonitoringSessionRepository,
        monitoring_session_state_manager: MonitoringSessionStateManager,
    ):
        self.monitoring_session_repository = monitoring_session_repository
        self.monitoring_session_state_manager = monitoring_session_state_manager

    def get_all(self):
        return {
            "sessions": self.monitoring_session_repository.get_all()
        }

    def create(self, data: CreateMonitoringSessionSchema):
        monitoring_session = self.monitoring_session_repository.create(data)

        return {"session": monitoring_session}

    def update(self, session_id: str, data: UpdateMonitoringSessionSchema):
        existing_monitoring_session = self.monitoring_session_repository.get_by_id(
            id=session_id
        )

        if not existing_monitoring_session:
            raise MonitoringSessionNotFoundException()

        monitoring_session = self.monitoring_session_repository.update(
            id=session_id, data=data
        )

        return {"session": monitoring_session}

    def remove(self, session_id: str):
        existing_monitoring_session = self.monitoring_session_repository.get_by_id(
            id=session_id
        )

        if not existing_monitoring_session:
            raise MonitoringSessionNotFoundException()

        existing_runtime_monitoring_session = self.monitoring_session_state_manager.get(session_id=session_id)

        if existing_runtime_monitoring_session is not None:
            if existing_runtime_monitoring_session.status() in [MONITORING_SESSION_STATUS.RUNNING, MONITORING_SESSION_STATUS.RETRYING]:
                raise MonitoringSessionIsActiveException()

            self.monitoring_session_state_manager.remove(session_id=session_id)

        self.monitoring_session_repository.delete(id=session_id)

        return {"session": None}


def get_monitoring_session_service(
    monitoring_session_repository: Annotated[
        MonitoringSessionRepository, Depends(get_monitoring_session_repository)
    ],
    monitoring_session_state_manager: Annotated[
        MonitoringSessionStateManager, Depends(get_monitoring_session_state_manager)
    ],
) -> MonitoringSessionService:
    return MonitoringSessionService(
        monitoring_session_repository=monitoring_session_repository,
        monitoring_session_state_manager=monitoring_session_state_manager,

    )
