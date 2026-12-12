from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.config import settings
from api.routers.monitoring import monitoring_router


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
    lifespan=lifespan
)


@app.get("/")
def health_check():
    return {
        "status": "ok"
    }


app.include_router(monitoring_router)
