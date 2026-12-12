from fastapi import Request

from sentinel.monitoring import RuntimeMonitoringSession
from sentinel.monitoring_init_params import MonitoringInitParams


class MonitoringSessionStateManager:
    recipient: dict[str, RuntimeMonitoringSession]

    def __init__(self, recipient: dict):
        self.recipient = recipient

    def get(self, session_id: str) -> RuntimeMonitoringSession | None:
        return self.recipient.get(session_id)

    def get_all(self) -> list[RuntimeMonitoringSession]:
        return [self.recipient[session_id] for session_id in self.recipient]

    def add(self, session: RuntimeMonitoringSession):
        self.recipient[session.id] = session

    def update(self, session_id: str, params: MonitoringInitParams):
        self.recipient[session_id].parameters = params

    def remove(self, session_id: str):
        del self.recipient[session_id]


def get_monitoring_session_state_manager(request: Request):
    return MonitoringSessionStateManager(
        recipient=request.app.state.monitoring_sessions
    )
