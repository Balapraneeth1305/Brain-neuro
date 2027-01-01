import os
from collections.abc import Iterator

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

load_dotenv()


class Base(DeclarativeBase):
    pass


def _database_url() -> str | None:
    value = os.getenv("DATABASE_URL")
    if not value:
        return None
    if value.startswith("postgres://"):
        return "postgresql+psycopg://" + value.removeprefix("postgres://")
    if value.startswith("postgresql://"):
        return "postgresql+psycopg://" + value.removeprefix("postgresql://")
    return value


DATABASE_URL = _database_url()
def _create_database_engine():
    if not DATABASE_URL:
        return None
    options = {}
    if DATABASE_URL.startswith("postgresql+"):
        options = {"connect_args": {"connect_timeout": 5}, "pool_timeout": 5}
    return create_engine(DATABASE_URL, pool_pre_ping=True, **options)


engine = _create_database_engine()
SessionLocal = (
    sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    if engine
    else None
)


def get_db() -> Iterator[Session | None]:
    if SessionLocal is None:
        yield None
        return
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
