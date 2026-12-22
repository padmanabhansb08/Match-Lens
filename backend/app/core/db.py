"""Sync SQLAlchemy engine/session factory (the pipeline and importer are sync; FastAPI runs sync
endpoints in a thread pool). Sessions never auto-commit: routes call `db.commit()` explicitly, so a
request that fails halfway leaves nothing behind."""
from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session

from app.core.config import get_settings


@lru_cache
def get_engine() -> Engine:
    return create_engine(get_settings().sync_database_url, pool_size=10, max_overflow=10, pool_pre_ping=True,
                         pool_recycle=1800)


def get_db() -> Iterator[Session]:
    with Session(get_engine(), expire_on_commit=False) as s:
        yield s
