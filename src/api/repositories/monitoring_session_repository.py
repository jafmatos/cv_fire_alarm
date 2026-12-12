from typing import Annotated

from fastapi import Depends
from sqlalchemy.orm import Session

from api.database.get_database import get_database
from api.database.models import MonitoringSessionModel
from api.schema.create_monitoring_session import CreateMonitoringSessionSchema
from api.schema.update_monitoring_session import UpdateMonitoringSessionSchema


class MonitoringSessionRepository:
    db: Session

    def __init__(self, db: Session):
        self.db = db

    def get_all(self) -> list[MonitoringSessionModel]:
        return self.db.query(MonitoringSessionModel).all()

    def get_by_id(self, id: str) -> MonitoringSessionModel | None:
        return (
            self.db.query(MonitoringSessionModel)
            .filter(MonitoringSessionModel.id == id)
            .first()
        )

    def create(self, data: CreateMonitoringSessionSchema) -> MonitoringSessionModel:
        session = MonitoringSessionModel(**data.model_dump(exclude_unset=True))
        self.db.add(session)
        self.db.commit()
        self.db.refresh(session)

        return session

    def update(
        self, id: str, data: UpdateMonitoringSessionSchema
    ) -> MonitoringSessionModel:
        partial_monitoring_session = MonitoringSessionModel(
            id=id, **data.model_dump(exclude_unset=True)
        )
        merged_monitoring_session = self.db.merge(partial_monitoring_session)

        self.db.commit()
        self.db.refresh(merged_monitoring_session)

        return merged_monitoring_session

    def delete(self, id: str) -> None:
        session = (
            self.db.query(MonitoringSessionModel)
            .filter(MonitoringSessionModel.id == id)
            .first()
        )

        if not session:
            return

        self.db.delete(session)
        self.db.commit()


def get_monitoring_session_repository(
    db: Annotated[Session, Depends(get_database)],
) -> MonitoringSessionRepository:
    return MonitoringSessionRepository(db=db)
