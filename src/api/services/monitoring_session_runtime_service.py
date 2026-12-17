from typing import Annotated

from fastapi import Depends
from fastapi.responses import StreamingResponse

from api.dependencies.get_monitoring_session_state_manager import (
    MonitoringSessionStateManager,
    get_monitoring_session_state_manager,
)
from api.exceptions.monitoring_session_exceptions import (
    MonitoringSessionIsNotActiveException,
    MonitoringSessionNotFoundException,
    MonitoringSessionStreamNotFoundException,
)
from api.repositories.monitoring_session_repository import (
    MonitoringSessionRepository,
    get_monitoring_session_repository,
)
from api.schema.monitoring_session_parameters_schema import (
    MonitoringSessionParametersSchema,
)
from api.services.monitoring_session_service import MonitoringSessionService
from sentinel.runtime_monitoring_session import RuntimeMonitoringSession


class MonitoringSessionRuntimeService:
    monitoring_session_repository: MonitoringSessionRepository
    monitoring_session_state_manager: MonitoringSessionStateManager

    def __init__(
        self,
        monitoring_session_repository: MonitoringSessionRepository,
        monitoring_session_state_manager: MonitoringSessionStateManager,
    ):
        self.monitoring_session_repository = monitoring_session_repository
        self.monitoring_session_state_manager = monitoring_session_state_manager

    def get_all(self):
        sessions = self.monitoring_session_state_manager.get_all()

        return {"sessions": [session.to_dict() for session in sessions]}

    def start(self, session_id: str):
        monitoring_session = self.monitoring_session_repository.get_by_id(session_id)

        if not monitoring_session:
            raise MonitoringSessionNotFoundException()

        runtime_monitoring_session = RuntimeMonitoringSession(
            id=monitoring_session.id,
            start_on_boot=monitoring_session.start_on_boot,
            parameters=MonitoringSessionParametersSchema(
                **monitoring_session.parameters
            ),
            
        )
        runtime_monitoring_session.start()

        self.monitoring_session_state_manager.add(session=runtime_monitoring_session)

        return {"session": runtime_monitoring_session.to_dict()}

    def stop(self, session_id: str):
        runtime_monitoring_session = self.monitoring_session_state_manager.get(
            session_id
        )

        if not runtime_monitoring_session:
            raise MonitoringSessionIsNotActiveException()

        runtime_monitoring_session.stop()

        return {"session": runtime_monitoring_session.to_dict()}

    def restart(self, session_id: str):
        monitoring_session = self.monitoring_session_repository.get_by_id(session_id)

        if not monitoring_session:
            raise MonitoringSessionNotFoundException()

        runtime_monitoring_session = self.monitoring_session_state_manager.get(
            session_id
        )

        if not runtime_monitoring_session:
            raise MonitoringSessionIsNotActiveException()

        self.monitoring_session_state_manager.update(
            session_id=session_id,
            params=MonitoringSessionParametersSchema(**monitoring_session.parameters),
        )
        runtime_monitoring_session.restart()

        return {"session": runtime_monitoring_session.to_dict()}

    def stream_video(self, session_id: str, stream_target: str):
        runtime_monitoring_session = self.monitoring_session_state_manager.get(
            session_id
        )

        if (
            not runtime_monitoring_session
            or runtime_monitoring_session._is_stopped_event is None
            or runtime_monitoring_session._is_stopped_event.is_set()
        ):
            raise MonitoringSessionIsNotActiveException()

        stream_buffer = runtime_monitoring_session.stream_buffers.get(stream_target)

        if not stream_buffer:
            raise MonitoringSessionStreamNotFoundException()

        return StreamingResponse(
            content=stream_buffer.stream_mjpeg(
                is_stopped_event=runtime_monitoring_session._is_stopped_event
            ),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )


def get_monitoring_session_runtime_service(
    monitoring_session_repository: Annotated[
        MonitoringSessionRepository, Depends(get_monitoring_session_repository)
    ],
    monitoring_session_state_manager: Annotated[
        MonitoringSessionStateManager, Depends(get_monitoring_session_state_manager)
    ],
) -> MonitoringSessionService:
    return MonitoringSessionRuntimeService(
        monitoring_session_repository=monitoring_session_repository,
        monitoring_session_state_manager=monitoring_session_state_manager,
    )
