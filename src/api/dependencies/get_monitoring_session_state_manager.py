from sentinel.monitoring_init_params import MonitoringInitParams
from fastapi import Request

from sentinel.monitoring import MonitoringSession


class MonitoringSessionStateManager:
    recipient: dict[str, MonitoringSession]
    
    def __init__(self, recipient: dict):
        self.recipient = recipient

    def get(self, session_id: str) -> MonitoringSession | None:
        return self.recipient.get(session_id)

    def get_all(self) -> list[dict]:
        return [
            self.recipient[session_id].to_dict()
            for session_id in self.recipient
        ]

    def add(self, session_id: str, value: MonitoringSession):
        self.recipient[session_id] = value

    def update(self, session_id: str, params: MonitoringInitParams):
        self.recipient[session_id].params = params

    def remove(self, session_id: str):
        del self.recipient[session_id]



def get_monitoring_session_state_manager(request: Request):
    return MonitoringSessionStateManager(recipient=request.app.state.monitoring_sessions)
    