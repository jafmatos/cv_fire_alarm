import uuid

from fastapi import Depends, HTTPException, status

from api.dependencies.get_monitoring_session_state_manager import (
    MonitoringSessionStateManager,
    get_monitoring_session_state_manager,
)
from api.schema.start_monitoring_params_schema import StartMonitoringParamsSchema
from sentinel.monitoring import MonitoringSession, MONITORING_SESSION_STATUS


class MonitoringSessionNotFoundException(HTTPException):
    def __init__(self):
        super().__init__(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Sessão não encontrada"
        )


class MonitoringSessionIsActiveException(HTTPException):
    def __init__(self):
        super().__init__(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A sessão está ativa"
        )


class MonitoringService:
    def __init__(self, session_state_manager: MonitoringSessionStateManager):
        self.session_state_manager = session_state_manager


    def get_sessions(self):
        return {
            "sessions": self.session_state_manager.get_all()
        }


    def create_session(self, params: StartMonitoringParamsSchema, start: bool = False):
        session_id = str(uuid.uuid4())
        monitoring_session = MonitoringSession(id=session_id, params=params)

        if start:
            monitoring_session.start()

        self.session_state_manager.add(session_id=session_id, value=monitoring_session)

        return {
            "session": monitoring_session.to_dict()
        }


    def update_session(self, session_id: str, params: StartMonitoringParamsSchema):
        monitoring_session = self.session_state_manager.get(session_id)

        if not monitoring_session:
            raise MonitoringSessionNotFoundException()

        if monitoring_session.status() in [MONITORING_SESSION_STATUS.RUNNING, MONITORING_SESSION_STATUS.RETRYING]:
            raise MonitoringSessionIsActiveException()

        self.session_state_manager.update(session_id=session_id, params=params)

        return {
            "session": monitoring_session.to_dict()
        }


    def pause_session(self, session_id: str):
        monitoring_session = self.session_state_manager.get(session_id)

        if not monitoring_session:
            raise MonitoringSessionNotFoundException()

        monitoring_session.stop()

        return {
            "session": monitoring_session.to_dict()
        }


    def start_session(self, session_id: str):
        monitoring_session = self.session_state_manager.get(session_id)

        if not monitoring_session:
            raise MonitoringSessionNotFoundException()

        monitoring_session.start()

        return {
            "session": monitoring_session.to_dict()
        }


    def remove_session(self, session_id: str):
        monitoring_session = self.session_state_manager.get(session_id)

        if not monitoring_session:
            raise MonitoringSessionNotFoundException()

        monitoring_session.stop()
        self.session_state_manager.remove(session_id)

        return {
            "message": "Sessão removida"
        }


def get_monitoring_service(session_state_manager: MonitoringSessionStateManager = Depends(get_monitoring_session_state_manager)) -> MonitoringService:
    return MonitoringService(session_state_manager)