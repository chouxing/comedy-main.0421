from datetime import date, datetime

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    video_path: str | None = Field(default=None, description="Single video absolute/relative path")
    video_paths: list[str] = Field(default_factory=list, description="Multiple video absolute/relative paths")
    capture_date: date | None = Field(default=None, description="If omitted use current date")
    detector_backend: str | None = Field(default=None, description="yolo (ByteTrack) or hog")
    frame_stride: int | None = Field(default=None, ge=1, le=120)
    output_video: bool = Field(default=False, description="Whether to render an annotated review video")


class IngestResponse(BaseModel):
    video_id: int
    capture_date: date
    tracks: int
    children_created: int
    observations: int
    scores_updated: int
    avg_track_quality: float | None = None
    avg_identity_confidence: float | None = None
    output_video_path: str | None = None
    output_video_url: str | None = None
    highlights_generated: int = 0
    highlight_results: list[dict] = Field(default_factory=list)
    highlight_errors: list[dict] = Field(default_factory=list)
    reid_debug: list[dict] = Field(default_factory=list)


class IngestBatchResponse(BaseModel):
    capture_date: date
    video_count: int
    children_created: int
    observations: int
    scores_updated: int
    highlights_generated: int
    highlight_errors: list[dict] = Field(default_factory=list)
    results: list[IngestResponse] = Field(default_factory=list)


class HighlightGenerateRequest(BaseModel):
    child_code: str = Field(..., description="Child code such as C0002")
    score_date: date = Field(..., description="YYYY-MM-DD")
    duration_sec: float = Field(default=10.0, ge=3.0, le=30.0)
    with_overlay: bool = Field(default=True)


class HighlightGenerateAllRequest(BaseModel):
    score_date: date = Field(..., description="YYYY-MM-DD")
    duration_sec: float = Field(default=10.0, ge=3.0, le=30.0)
    with_overlay: bool = Field(default=True)


class HighlightOut(BaseModel):
    child_id: int
    child_code: str
    score_date: date
    duration_sec: float
    video_id: int
    source_path: str
    clip_start_sec: float
    clip_end_sec: float
    highlight_score: float
    output_video_path: str | None
    output_video_url: str | None
    evidence: dict


class HighlightGenerateError(BaseModel):
    child_code: str
    error: str


class HighlightBatchOut(BaseModel):
    score_date: date
    duration_sec: float
    with_overlay: bool
    generated_count: int
    failed_count: int
    results: list[HighlightOut] = Field(default_factory=list)
    errors: list[HighlightGenerateError] = Field(default_factory=list)


class ChildSummary(BaseModel):
    id: int
    code: str
    created_at: datetime

    class Config:
        from_attributes = True


class ChildMergeActionOut(BaseModel):
    kept_child_id: int
    kept_child_code: str
    merged_child_id: int
    merged_child_code: str
    similarity: float
    moved_observations: int
    moved_scores: int
    moved_highlights: int


class ReconcileChildrenOut(BaseModel):
    merged_count: int
    remaining_children: int
    actions: list[ChildMergeActionOut] = Field(default_factory=list)


class PhotoItem(BaseModel):
    observation_id: int
    child_id: int
    child_code: str
    timestamp_sec: float
    confidence: float
    image_url: str | None
    bbox: list[float]


class HighlightClipOut(BaseModel):
    child_id: int
    child_code: str
    score_date: date
    duration_sec: float
    video_id: int
    source_path: str
    clip_start_sec: float
    clip_end_sec: float
    highlight_score: float
    output_video_path: str | None
    output_video_url: str | None
    evidence: dict


class DailyScoreOut(BaseModel):
    child_id: int
    child_code: str
    score_date: date
    focus: float
    stability: float
    interaction: float
    activity: float
    adaptability: float
    learning: float
    evidence: dict


class ClassAverageOut(BaseModel):
    score_date: date
    children_count: int
    focus: float
    stability: float
    interaction: float
    activity: float
    adaptability: float
    learning: float


class SystemMethodSummary(BaseModel):
    system_name: str
    detector: str
    tracker: str
    identity_model: str
    identity_formula: str
    focus_formula: str
    stability_formula: str
    interaction_formula: str
    activity_formula: str
    adaptability_formula: str
    score_confidence_formula: str
    key_features: list[str]
    outputs: list[str]
