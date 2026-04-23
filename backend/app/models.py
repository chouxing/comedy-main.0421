from datetime import datetime

from sqlalchemy import JSON, Date, DateTime, Float, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Child(Base):
    __tablename__ = "children"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    code: Mapped[str] = mapped_column(String(32), unique=True, nullable=False, index=True)
    embedding: Mapped[list[float] | None] = mapped_column(JSON, nullable=True)
    embedding_bank: Mapped[list[list[float]] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)

    observations: Mapped[list["Observation"]] = relationship(back_populates="child")
    scores: Mapped[list["DailyScore"]] = relationship(back_populates="child")
    highlights: Mapped[list["HighlightClip"]] = relationship(back_populates="child")


class Video(Base):
    __tablename__ = "videos"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    source_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    capture_date: Mapped[Date] = mapped_column(Date, nullable=False, index=True)
    fps: Mapped[float] = mapped_column(Float, nullable=False)
    frame_count: Mapped[int] = mapped_column(Integer, nullable=False)
    ingested_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)

    observations: Mapped[list["Observation"]] = relationship(back_populates="video")
    highlights: Mapped[list["HighlightClip"]] = relationship(back_populates="video")


class Observation(Base):
    __tablename__ = "observations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id"), nullable=False, index=True)
    child_id: Mapped[int] = mapped_column(ForeignKey("children.id"), nullable=False, index=True)
    frame_index: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    timestamp_sec: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    bbox_x1: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y1: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_x2: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y2: Mapped[float] = mapped_column(Float, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    track_local_id: Mapped[int] = mapped_column(Integer, nullable=False)
    pose_angles: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    image_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)

    video: Mapped["Video"] = relationship(back_populates="observations")
    child: Mapped["Child"] = relationship(back_populates="observations")


class DailyScore(Base):
    __tablename__ = "daily_scores"
    __table_args__ = (UniqueConstraint("child_id", "score_date", name="uq_child_score_date"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    child_id: Mapped[int] = mapped_column(ForeignKey("children.id"), nullable=False, index=True)
    score_date: Mapped[Date] = mapped_column(Date, nullable=False, index=True)
    focus: Mapped[float] = mapped_column(Float, nullable=False)
    stability: Mapped[float] = mapped_column(Float, nullable=False)
    interaction: Mapped[float] = mapped_column(Float, nullable=False)
    activity: Mapped[float] = mapped_column(Float, nullable=False)
    adaptability: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    learning: Mapped[float] = mapped_column(Float, nullable=False)
    evidence: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False,
    )

    child: Mapped["Child"] = relationship(back_populates="scores")


class HighlightClip(Base):
    __tablename__ = "highlight_clips"
    __table_args__ = (UniqueConstraint("child_id", "score_date", name="uq_child_highlight_date"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    child_id: Mapped[int] = mapped_column(ForeignKey("children.id"), nullable=False, index=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id"), nullable=False, index=True)
    score_date: Mapped[Date] = mapped_column(Date, nullable=False, index=True)
    duration_sec: Mapped[float] = mapped_column(Float, nullable=False)
    clip_start_sec: Mapped[float] = mapped_column(Float, nullable=False)
    clip_end_sec: Mapped[float] = mapped_column(Float, nullable=False)
    highlight_score: Mapped[float] = mapped_column(Float, nullable=False)
    source_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    output_video_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    output_video_url: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    evidence: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False,
    )

    child: Mapped["Child"] = relationship(back_populates="highlights")
    video: Mapped["Video"] = relationship(back_populates="highlights")
