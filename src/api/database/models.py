import uuid

from sqlalchemy import Boolean, Column, PickleType, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from api.database.get_database import Base


class MonitoringSessionModel(Base):
    __tablename__ = "monitoring_sessions"
    
    id: Mapped[str] = mapped_column(Uuid(as_uuid=False), primary_key=True, index=True, default=lambda: str(uuid.uuid4()))
    label = Column(String, nullable=True)
    start_on_boot = Column(Boolean, default=True)
    parameters = Column(PickleType, nullable=False)