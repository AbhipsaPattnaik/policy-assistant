"""SQLAlchemy database configuration for the Company Policy Assistant."""

from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, sessionmaker

# Locate the project root.
# database.py -> database -> app -> project root
ROOT = Path(__file__).resolve().parents[2]

# Path to the existing SQLite database.
DATABASE_DIR = ROOT / "database"
DATABASE_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_PATH = DATABASE_DIR / "company_policy_assistant.db"

# SQLite connection URL.
DATABASE_URL = f"sqlite:///{DATABASE_PATH.as_posix()}"

# Create SQLAlchemy engine.
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    echo=False
)


# Enable foreign-key enforcement for every connection.
@event.listens_for(engine, "connect")
def enable_foreign_keys(dbapi_connection, connection_record):
    """Enable SQLite foreign-key constraints."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


# Create a session factory.
SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False
)


# Base class for all SQLAlchemy models.
class Base(DeclarativeBase):
    """Base class for database models."""
    pass


def get_db():
    """Provide a database session and close it after use."""
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()