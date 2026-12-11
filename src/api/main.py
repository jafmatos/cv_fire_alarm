from fastapi import FastAPI

from api.config import settings
from api.routers.monitoring import monitoring_router

app = FastAPI(
    title=settings.API_TITLE,
    description=settings.API_DESCRIPTION,
    version=settings.API_VERSION,
    docs_url=settings.API_DOCS_PATH,
    debug=settings.DEBUG
)


@app.get("/")
def health_check():
    return {
        "status": "ok"
    }

app.include_router(monitoring_router)
