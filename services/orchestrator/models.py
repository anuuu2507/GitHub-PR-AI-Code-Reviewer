import uuid

from sqlalchemy import (
    BigInteger,
    Column,
    Integer,
    Text,
    TIMESTAMP,
    ForeignKey,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.sql import func

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


Base = declarative_base()


class PullRequest(Base):
    __tablename__ = "pull_requests"

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    repo_full_name = Column(Text, nullable=False)
    pr_number = Column(Integer, nullable=False)
    head_sha = Column(Text, nullable=False)
    installation_id = Column(BigInteger, nullable=False)
    status = Column(Text, nullable=False, default="pending")

    created_at = Column(
        TIMESTAMP(timezone=True),
        server_default=func.now(),
    )


class Finding(Base):
    __tablename__ = "findings"

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    pr_id = Column(
        UUID(as_uuid=True),
        ForeignKey("pull_requests.id"),
        nullable=False,
    )

    file = Column(Text, nullable=True)
    line = Column(Integer, nullable=True)
    severity = Column(Text, nullable=True)
    message = Column(Text, nullable=True)
    agent = Column(Text, nullable=True)

    created_at = Column(
        TIMESTAMP(timezone=True),
        server_default=func.now(),
    )


class Pattern(Base):
    __tablename__ = "patterns"

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    repo_full_name = Column(Text, nullable=False)
    pattern_text = Column(Text, nullable=False)
    frequency = Column(Integer, default=1)

    updated_at = Column(
        TIMESTAMP(timezone=True),
        server_default=func.now(),
    )


class AnalyzeRequest(BaseModel):
    pr_id: uuid.UUID

    pr_number: int = Field(gt=0)

    repo_full_name: str = Field(
        min_length=3,
        max_length=255,
    )

    head_sha: str = Field(min_length=1)

    installation_id: int = Field(gt=0)


class Settings(BaseSettings):
    database_url: str = (
        "postgresql+asyncpg://user:password@postgres:5432/codereviewer"
    )

    github_app_id: str = ""
    github_app_private_key: str = ""

    class Config:
        env_file = ".env"