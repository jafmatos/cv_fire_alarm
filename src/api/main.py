from api.routers.monitoring_session.monitoring_sessions_incidents import monitoring_sessions_incidents_router
from api.routers.monitoring_session.monitoring_sessions_logs import monitoring_sessions_logs_router
from api.routers.monitoring_session.monitoring_sessions_runtime import monitoring_session_runtime_router
from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.config import settings
from api.database import models
from api.database.get_database import SessionLocal, engine
from api.dependencies.get_monitoring_session_state_manager import (
    MonitoringSessionStateManager,
)
from api.repositories.monitoring_session_repository import MonitoringSessionRepository
from api.routers.monitoring_session.monitoring_sessions import monitoring_session_router
from api.services.monitoring_session_runtime_service import (
    MonitoringSessionRuntimeService,
)

models.Base.metadata.create_all(bind=engine)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.monitoring_sessions = {}

        db = SessionLocal()
        monitoring_session_repository = MonitoringSessionRepository(db=db)
        monitoring_session_state_manager = MonitoringSessionStateManager(
            recipient=app.state.monitoring_sessions
        )
        monitoring_session_runtime_service = MonitoringSessionRuntimeService(
            monitoring_session_repository=monitoring_session_repository,
            monitoring_session_state_manager=monitoring_session_state_manager,
        )

        monitoring_sessions = monitoring_session_repository.get_all()

        for monitoring_session in monitoring_sessions:
            monitoring_session_runtime_service.start(session_id=monitoring_session.id)

        yield

    finally:
        for session in app.state.monitoring_sessions.values():
            session.stop()

        del app.state.monitoring_sessions


app = FastAPI(
    title=settings.API_TITLE,
    description=settings.API_DESCRIPTION,
    version=settings.API_VERSION,
    docs_url=settings.API_DOCS_PATH,
    debug=settings.DEBUG,
    lifespan=lifespan,
)


@app.get("/")
def health_check():
    return {"status": "ok"}


app.include_router(monitoring_session_router)
app.include_router(monitoring_session_runtime_router)
app.include_router(monitoring_sessions_logs_router)
app.include_router(monitoring_sessions_incidents_router)