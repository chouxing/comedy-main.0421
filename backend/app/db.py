from typing import Generator

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session, sessionmaker

from .config import settings
from .models import Base

engine = create_engine(settings.database_url, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
    with engine.begin() as conn:
        inspector = inspect(conn)
        child_columns = {col["name"] for col in inspector.get_columns("children")}
        if "embedding_bank" not in child_columns:
            conn.execute(text("ALTER TABLE children ADD COLUMN embedding_bank JSON"))
        columns = {col["name"] for col in inspector.get_columns("observations")}
        if "pose_angles" not in columns:
            conn.execute(text("ALTER TABLE observations ADD COLUMN pose_angles JSON"))
        daily_score_columns = {col["name"] for col in inspector.get_columns("daily_scores")}
        if "adaptability" not in daily_score_columns:
            conn.execute(text("ALTER TABLE daily_scores ADD COLUMN adaptability FLOAT DEFAULT 0"))
        table_names = set(inspector.get_table_names())
        if "highlight_clips" not in table_names:
            conn.execute(
                text(
                    """
                    CREATE TABLE highlight_clips (
                        id SERIAL PRIMARY KEY,
                        child_id INTEGER NOT NULL REFERENCES children(id),
                        video_id INTEGER NOT NULL REFERENCES videos(id),
                        score_date DATE NOT NULL,
                        duration_sec FLOAT NOT NULL,
                        clip_start_sec FLOAT NOT NULL,
                        clip_end_sec FLOAT NOT NULL,
                        highlight_score FLOAT NOT NULL,
                        source_path VARCHAR(1024) NOT NULL,
                        output_video_path VARCHAR(1024),
                        output_video_url VARCHAR(1024),
                        evidence JSON NOT NULL DEFAULT '{}'::json,
                        created_at TIMESTAMP NOT NULL DEFAULT NOW(),
                        updated_at TIMESTAMP NOT NULL DEFAULT NOW(),
                        CONSTRAINT uq_child_highlight_date UNIQUE (child_id, score_date)
                    )
                    """
                )
            )
