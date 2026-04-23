from datetime import date
import io

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Child, DailyScore, Observation, Video
from ..schemas import (
    ChildSummary,
    ReconcileChildrenOut,
    ClassAverageOut,
    DailyScoreOut,
    IngestBatchResponse,
    HighlightBatchOut,
    HighlightClipOut,
    HighlightGenerateAllRequest,
    HighlightGenerateRequest,
    HighlightOut,
    IngestRequest,
    IngestResponse,
    PhotoItem,
    SystemMethodSummary,
)
from ..services.highlight import (
    generate_highlight_for_child_code,
    generate_highlights_for_date,
    get_highlight_for_child_and_date,
    list_highlights_for_date,
)
from ..services.reconcile import reconcile_children
from ..services.video_ingest import ingest_video, ingest_videos

router = APIRouter(prefix="/api", tags=["kids-vision"])


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/system/method", response_model=SystemMethodSummary)
def get_system_method() -> SystemMethodSummary:
    return SystemMethodSummary(
        system_name="Kids Vision Tracker",
        detector="YOLO pose detection",
        tracker="ByteTrack short-term tracking with pose angles",
        identity_model="Appearance embedding + cosine similarity + margin + track quality",
        identity_formula="identity_confidence = 0.60 * normalized_similarity + 0.20 * normalized_margin + 0.20 * track_quality",
        focus_formula="focus = 100 * (0.35 * behavior_stability + 0.25 * continuity + 0.20 * direction_stability + 0.20 * posture_stability), where behavior_stability = 0.7 * low_motion_ratio + 0.3 * (1 - high_motion_ratio)",
        stability_formula="stability = 100 * (0.35 * speed_consistency + 0.30 * continuity + 0.20 * direction_stability + 0.15 * posture_stability); posture_stability uses pose when available, otherwise bbox-area fallback",
        interaction_formula="interaction = 100 * (interaction_frames / appearance_frames); evidence also reports interaction_seconds and interaction_level based on close-distance co-presence",
        activity_formula="activity = pose mode: 100 * (activity_angle_change_count / activity_count_medium_threshold); fallback: 100 * (mean_speed_px_s / 70)",
        adaptability_formula="adaptability = 100 * (0.35 * adjustment_speed + 0.35 * post_transition_stability + 0.20 * state_consistency + 0.10 * continuity_after_transition) using auto-detected state transitions over fixed time windows",
        score_confidence_formula="score_confidence = 100 * (0.40 * mean_detection_confidence + 0.35 * continuity + 0.25 * sample_adequacy)",
        key_features=[
            "pose_angles",
            "activity_angle_change_count",
            "interaction_seconds",
            "adaptability_transition_count",
            "adaptability_adjustment_speed",
            "adaptability_post_transition_stability",
            "adaptability_state_consistency",
            "torso_tilt_std",
            "behavior_stability",
            "direction_stability",
            "posture_stability",
            "mean_speed_px_s",
            "std_speed_px_s",
            "continuity",
            "low_motion_ratio",
            "high_motion_ratio",
            "direction_change_ratio",
            "mean_area_change_ratio",
            "track_quality",
            "identity_confidence",
            "score_confidence",
        ],
        outputs=[
            "child_id",
            "focus",
            "stability",
            "interaction",
            "activity",
            "adaptability",
            "score_confidence",
            "annotated_video",
        ],
    )


@router.get("/line/entry")
def line_entry(request: Request) -> dict[str, str]:
    base = str(request.base_url).rstrip("/")
    return {"url": f"{base}/line"}


@router.get("/line/qr")
def line_qr(request: Request) -> Response:
    try:
        import qrcode
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail="qrcode package is not installed") from exc

    base = str(request.base_url).rstrip("/")
    target = f"{base}/line"

    image = qrcode.make(target)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return Response(content=buffer.getvalue(), media_type="image/png")


@router.post("/ingest", response_model=IngestResponse | IngestBatchResponse)
def ingest(req: IngestRequest, db: Session = Depends(get_db)) -> IngestResponse | IngestBatchResponse:
    try:
        video_paths = [path.strip() for path in req.video_paths if path.strip()]
        if req.video_path and req.video_path.strip():
            video_paths.append(req.video_path.strip())
        if not video_paths:
            raise ValueError("Provide at least one video_path or video_paths item")

        if len(video_paths) == 1:
            result = ingest_video(
                db,
                video_paths[0],
                capture_date=req.capture_date,
                detector_backend=req.detector_backend,
                frame_stride=req.frame_stride,
                output_video=req.output_video,
            )
            return IngestResponse(**result.to_dict())

        result = ingest_videos(
            db,
            video_paths,
            capture_date=req.capture_date,
            detector_backend=req.detector_backend,
            frame_stride=req.frame_stride,
            output_video=req.output_video,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        db.rollback()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return IngestBatchResponse(**result.to_dict())


@router.post("/highlights/generate", response_model=HighlightOut)
def generate_highlight(req: HighlightGenerateRequest, db: Session = Depends(get_db)) -> HighlightOut:
    try:
        result = generate_highlight_for_child_code(
            db=db,
            child_code=req.child_code,
            score_date=req.score_date,
            duration_sec=req.duration_sec,
            with_overlay=req.with_overlay,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return HighlightOut(**result.to_dict())


@router.post("/highlights/generate-all", response_model=HighlightBatchOut)
def generate_highlights(req: HighlightGenerateAllRequest, db: Session = Depends(get_db)) -> HighlightBatchOut:
    result = generate_highlights_for_date(
        db=db,
        score_date=req.score_date,
        duration_sec=req.duration_sec,
        with_overlay=req.with_overlay,
    )
    return HighlightBatchOut(**result.to_dict())


@router.get("/highlights", response_model=list[HighlightClipOut])
def get_highlights(
    score_date: date = Query(..., description="YYYY-MM-DD"),
    db: Session = Depends(get_db),
) -> list[HighlightClipOut]:
    results = list_highlights_for_date(db=db, score_date=score_date)
    return [HighlightClipOut(**item.to_dict()) for item in results]


@router.get("/children/{child_id}/highlight", response_model=HighlightClipOut)
def get_child_highlight(
    child_id: int,
    score_date: date = Query(..., description="YYYY-MM-DD"),
    db: Session = Depends(get_db),
) -> HighlightClipOut:
    child = db.query(Child).filter(Child.id == child_id).one_or_none()
    if child is None:
        raise HTTPException(status_code=404, detail=f"Child id not found: {child_id}")
    result = get_highlight_for_child_and_date(db=db, child_id=child_id, score_date=score_date)
    if result is None:
        raise HTTPException(status_code=404, detail=f"No highlight data for {child.code} on {score_date}")
    return HighlightClipOut(**result.to_dict())


@router.get("/children", response_model=list[ChildSummary])
def list_children(db: Session = Depends(get_db)) -> list[ChildSummary]:
    rows = db.query(Child).order_by(Child.id.asc()).all()
    return rows


@router.post("/children/reconcile", response_model=ReconcileChildrenOut)
def reconcile_child_ids(db: Session = Depends(get_db)) -> ReconcileChildrenOut:
    result = reconcile_children(db=db)
    return ReconcileChildrenOut(**result.to_dict())


@router.get("/scores/class-average", response_model=ClassAverageOut)
def get_class_average(
    score_date: date = Query(..., description="YYYY-MM-DD"),
    db: Session = Depends(get_db),
) -> ClassAverageOut:
    rows = db.query(DailyScore).filter(DailyScore.score_date == score_date).all()
    if not rows:
        raise HTTPException(status_code=404, detail=f"No class average data on {score_date}")

    count = len(rows)
    return ClassAverageOut(
        score_date=score_date,
        children_count=count,
        focus=round(sum(row.focus for row in rows) / count, 2),
        stability=round(sum(row.stability for row in rows) / count, 2),
        interaction=round(sum(row.interaction for row in rows) / count, 2),
        activity=round(sum(row.activity for row in rows) / count, 2),
        adaptability=round(sum(row.adaptability for row in rows) / count, 2),
        learning=round(sum(row.learning for row in rows) / count, 2),
    )


@router.get("/children/by-code/{code}", response_model=ChildSummary)
def get_child_by_code(code: str, db: Session = Depends(get_db)) -> ChildSummary:
    child = db.query(Child).filter(Child.code == code.upper()).one_or_none()
    if child is None:
        raise HTTPException(status_code=404, detail=f"Child code not found: {code}")
    return child


@router.get("/children/{child_id}/photos", response_model=list[PhotoItem])
def get_child_photos(
    child_id: int,
    score_date: date = Query(..., description="YYYY-MM-DD"),
    db: Session = Depends(get_db),
) -> list[PhotoItem]:
    child = db.query(Child).filter(Child.id == child_id).one_or_none()
    if child is None:
        raise HTTPException(status_code=404, detail=f"Child id not found: {child_id}")

    rows = (
        db.query(Observation)
        .join(Video, Observation.video_id == Video.id)
        .filter(Observation.child_id == child_id, Video.capture_date == score_date)
        .order_by(Observation.timestamp_sec.asc())
        .all()
    )

    items: list[PhotoItem] = []
    for row in rows:
        image_url = f"/media/{row.image_path}" if row.image_path else None
        items.append(
            PhotoItem(
                observation_id=row.id,
                child_id=child.id,
                child_code=child.code,
                timestamp_sec=row.timestamp_sec,
                confidence=row.confidence,
                image_url=image_url,
                bbox=[row.bbox_x1, row.bbox_y1, row.bbox_x2, row.bbox_y2],
            )
        )
    return items


@router.get("/children/{child_id}/scores", response_model=DailyScoreOut)
def get_child_scores(
    child_id: int,
    score_date: date = Query(..., description="YYYY-MM-DD"),
    db: Session = Depends(get_db),
) -> DailyScoreOut:
    child = db.query(Child).filter(Child.id == child_id).one_or_none()
    if child is None:
        raise HTTPException(status_code=404, detail=f"Child id not found: {child_id}")

    row = db.query(DailyScore).filter(DailyScore.child_id == child_id, DailyScore.score_date == score_date).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail=f"No score data for {child.code} on {score_date}")

    return DailyScoreOut(
        child_id=child.id,
        child_code=child.code,
        score_date=row.score_date,
        focus=row.focus,
        stability=row.stability,
        interaction=row.interaction,
        activity=row.activity,
        adaptability=row.adaptability,
        learning=row.learning,
        evidence=row.evidence,
    )
