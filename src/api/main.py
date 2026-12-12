from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.config import settings
from api.database import models
from api.database.get_database import engine
from api.routers.monitoring_sessions import monitoring_session_router
from api.routers.monitoring_sessions_runtime import monitoring_session_runtime_router

models.Base.metadata.create_all(bind=engine)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.monitoring_sessions = {}

    yield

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
