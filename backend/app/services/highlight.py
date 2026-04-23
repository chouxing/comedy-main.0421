from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import settings
from ..models import Child, DailyScore, HighlightClip, Observation, Video


@dataclass
class HighlightResult:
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
    evidence: dict[str, float | int | str]

    def to_dict(self) -> dict:
        return {
            "child_id": self.child_id,
            "child_code": self.child_code,
            "score_date": self.score_date,
            "duration_sec": self.duration_sec,
            "video_id": self.video_id,
            "source_path": self.source_path,
            "clip_start_sec": round(self.clip_start_sec, 3),
            "clip_end_sec": round(self.clip_end_sec, 3),
            "highlight_score": round(self.highlight_score, 2),
            "output_video_path": self.output_video_path,
            "output_video_url": self.output_video_url,
            "evidence": self.evidence,
        }


@dataclass
class _Candidate:
    video: Video
    start_sec: float
    end_sec: float
    score: float
    evidence: dict[str, float | int | str]


@dataclass
class HighlightGenerateError:
    child_code: str
    error: str


@dataclass
class HighlightBatchResult:
    score_date: date
    duration_sec: float
    with_overlay: bool
    results: list[HighlightResult]
    errors: list[HighlightGenerateError]

    def to_dict(self) -> dict:
        return {
            "score_date": self.score_date,
            "duration_sec": self.duration_sec,
            "with_overlay": self.with_overlay,
            "generated_count": len(self.results),
            "failed_count": len(self.errors),
            "results": [item.to_dict() for item in self.results],
            "errors": [{"child_code": item.child_code, "error": item.error} for item in self.errors],
        }


def _center(obs: Observation) -> np.ndarray:
    return np.array([(obs.bbox_x1 + obs.bbox_x2) / 2.0, (obs.bbox_y1 + obs.bbox_y2) / 2.0], dtype=np.float32)


def _area(obs: Observation) -> float:
    return max(1.0, (obs.bbox_x2 - obs.bbox_x1) * (obs.bbox_y2 - obs.bbox_y1))


def _clip_100(value: float) -> float:
    return float(max(0.0, min(100.0, value)))


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _pose_value(obs: Observation, key: str) -> float | None:
    pose = obs.pose_angles or {}
    value = pose.get(key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _build_interaction_lookup(rows: list[tuple[Observation, Video]]) -> dict[tuple[int, int, int], int]:
    frame_groups: dict[tuple[int, int], list[Observation]] = defaultdict(list)
    for obs, _ in rows:
        frame_groups[(obs.video_id, obs.frame_index)].append(obs)

    interaction_lookup: dict[tuple[int, int, int], int] = {}
    for (video_id, frame_index), group in frame_groups.items():
        for obs in group:
            is_close = 0
            c1 = _center(obs)
            for other in group:
                if other.child_id == obs.child_id:
                    continue
                if np.linalg.norm(c1 - _center(other)) <= settings.interaction_distance_px:
                    is_close = 1
                    break
            interaction_lookup[(obs.child_id, video_id, frame_index)] = is_close
    return interaction_lookup


def _score_by_strategy(features: dict[str, float], strategy: str) -> float:
    quality_gate = features["quality_gate"]
    activity_score = features["activity_score"]
    peak_motion_score = features["peak_motion_score"]
    interaction_score = features["interaction_score"]
    pose_change_score = features["pose_change_score"]
    transition_score = features["transition_score"]
    continuity_score = features["continuity_score"]
    visibility_score = features["visibility_score"]

    if strategy == "interaction":
        return (
            0.28 * quality_gate
            + 0.36 * interaction_score
            + 0.16 * pose_change_score
            + 0.12 * transition_score
            + 0.08 * peak_motion_score
        )
    if strategy == "activity":
        return (
            0.26 * quality_gate
            + 0.22 * activity_score
            + 0.24 * peak_motion_score
            + 0.18 * pose_change_score
            + 0.10 * continuity_score
        )
    if strategy == "transition":
        return (
            0.28 * quality_gate
            + 0.34 * transition_score
            + 0.18 * pose_change_score
            + 0.10 * interaction_score
            + 0.10 * visibility_score
        )
    return (
        0.35 * quality_gate
        + 0.18 * activity_score
        + 0.17 * peak_motion_score
        + 0.15 * interaction_score
        + 0.15 * pose_change_score
    )


def _window_score(
    child_id: int,
    video: Video,
    window_obs: list[Observation],
    interaction_lookup: dict[tuple[int, int, int], int],
    duration_sec: float,
) -> tuple[float, dict[str, float | int | str]]:
    if not window_obs:
        return 0.0, {}

    ordered = sorted(window_obs, key=lambda obs: obs.timestamp_sec)
    fps = float(video.fps if video.fps > 0 else 30.0)

    span = max(1e-3, ordered[-1].timestamp_sec - ordered[0].timestamp_sec)
    coverage_ratio = min(1.0, span / max(1e-3, duration_sec))
    observation_density = min(1.0, len(ordered) / max(1.0, duration_sec * max(1.0, fps / max(1, settings.frame_stride))))
    confidence = float(np.mean([obs.confidence for obs in ordered]))

    speeds: list[float] = []
    pose_change_hits = 0
    pose_change_pairs = 0
    direction_changes: list[float] = []
    area_change_ratios: list[float] = []
    event_peaks: list[tuple[float, float, str]] = []
    previous_motion: np.ndarray | None = None
    for prev, curr in zip(ordered, ordered[1:]):
        dt = max(1e-3, curr.timestamp_sec - prev.timestamp_sec)
        delta = _center(curr) - _center(prev)
        speed = float(np.linalg.norm(delta) / dt)
        speeds.append(speed)

        if np.linalg.norm(delta) > 1e-6:
            if previous_motion is not None and np.linalg.norm(previous_motion) > 1e-6:
                cosine = float(
                    np.clip(
                        np.dot(previous_motion, delta)
                        / max(1e-6, np.linalg.norm(previous_motion) * np.linalg.norm(delta)),
                        -1.0,
                        1.0,
                    )
                )
                direction_changes.append(float(np.degrees(np.arccos(cosine))))
            previous_motion = delta

        prev_area = _area(prev)
        curr_area = _area(curr)
        area_change = abs(curr_area - prev_area) / max(prev_area, curr_area, 1.0)
        area_change_ratios.append(area_change)

        pose_delta = 0.0
        pose_keys = set((prev.pose_angles or {}).keys()) & set((curr.pose_angles or {}).keys())
        for key in pose_keys:
            prev_value = _pose_value(prev, key)
            curr_value = _pose_value(curr, key)
            if prev_value is None or curr_value is None:
                continue
            pose_change_pairs += 1
            diff = abs(curr_value - prev_value)
            if diff >= settings.pose_angle_change_deg:
                pose_change_hits += 1
            pose_delta = max(pose_delta, diff)

        interaction_hit = float(interaction_lookup.get((child_id, video.id, curr.frame_index), 0))
        event_strength = (
            0.34 * min(1.0, speed / 90.0)
            + 0.28 * min(1.0, pose_delta / max(1.0, settings.pose_angle_change_deg * 1.5))
            + 0.20 * interaction_hit
            + 0.10 * min(1.0, area_change / max(1e-6, settings.focus_area_change_ratio))
        )
        if direction_changes:
            event_strength += 0.08 * min(1.0, direction_changes[-1] / max(1.0, settings.focus_direction_change_deg))

        event_kind = "motion_peak"
        if interaction_hit >= 1.0 and event_strength >= 0.45:
            event_kind = "interaction_peak"
        elif pose_delta >= settings.pose_angle_change_deg:
            event_kind = "pose_peak"
        elif direction_changes and direction_changes[-1] >= settings.focus_direction_change_deg:
            event_kind = "transition_peak"
        event_peaks.append((event_strength, curr.timestamp_sec, event_kind))

    mean_speed = _mean(speeds)
    peak_speed = max(speeds) if speeds else 0.0
    activity_score = _clip_100((mean_speed / 70.0) * 100.0)
    peak_motion_score = _clip_100((peak_speed / 110.0) * 100.0)
    pose_change_ratio = pose_change_hits / max(1, pose_change_pairs)
    pose_change_score = pose_change_ratio * 100.0

    interaction_ratio = float(
        np.mean([interaction_lookup.get((child_id, video.id, obs.frame_index), 0) for obs in ordered])
    )
    interaction_score = interaction_ratio * 100.0

    areas = [_area(obs) for obs in ordered]
    frame_indices = [obs.frame_index for obs in ordered]
    continuity = len(set(frame_indices)) / max(1, max(frame_indices) - min(frame_indices) + 1)
    continuity_score = continuity * 100.0
    direction_change_ratio = (
        float(np.mean(np.array(direction_changes) >= settings.focus_direction_change_deg))
        if direction_changes
        else 0.0
    )
    direction_change_score = direction_change_ratio * 100.0
    mean_area_change_ratio = _mean(area_change_ratios)
    transition_score = _clip_100(
        100.0
        * (
            0.55 * min(1.0, mean_area_change_ratio / max(1e-6, settings.focus_area_change_ratio))
            + 0.45 * direction_change_ratio
        )
    )

    mean_area = float(np.mean(areas)) if areas else 1.0
    visibility_score = _clip_100(
        100.0 * (0.40 * coverage_ratio + 0.25 * observation_density + 0.20 * confidence + 0.15 * min(1.0, mean_area / 30000.0))
    )
    quality_gate = 0.60 * visibility_score + 0.40 * continuity_score
    excitement_score = (
        0.20 * activity_score
        + 0.20 * peak_motion_score
        + 0.24 * pose_change_score
        + 0.20 * interaction_score
        + 0.16 * transition_score
    )
    feature_scores = {
        "visibility_score": visibility_score,
        "continuity_score": continuity_score,
        "activity_score": activity_score,
        "peak_motion_score": peak_motion_score,
        "interaction_score": interaction_score,
        "pose_change_score": pose_change_score,
        "transition_score": transition_score,
        "quality_gate": quality_gate,
        "excitement_score": excitement_score,
    }
    strategy_scores = {
        "interaction": _score_by_strategy(feature_scores, "interaction"),
        "activity": _score_by_strategy(feature_scores, "activity"),
        "transition": _score_by_strategy(feature_scores, "transition"),
        "balanced": _score_by_strategy(feature_scores, "balanced"),
    }
    strategy_name = max(strategy_scores, key=strategy_scores.get)
    strategy_score = strategy_scores[strategy_name]
    score = 0.80 * strategy_score + 0.20 * excitement_score

    dominant_scores = {
        "interaction_peak": interaction_score,
        "pose_peak": pose_change_score,
        "motion_peak": peak_motion_score,
        "transition_peak": transition_score,
    }
    event_label = max(dominant_scores, key=dominant_scores.get)
    strategy_event_label = {
        "interaction": "interaction_peak",
        "activity": "motion_peak",
        "transition": "transition_peak",
        "balanced": event_label,
    }.get(strategy_name, event_label)
    event_peak_sec = ordered[0].timestamp_sec + min(span / 2.0, duration_sec / 2.0)
    if event_peaks:
        matching_peaks = [item for item in event_peaks if item[2] == strategy_event_label]
        chosen_peak_pool = matching_peaks or event_peaks
        _, event_peak_sec, peak_kind = max(chosen_peak_pool, key=lambda item: item[0])
        if dominant_scores.get(peak_kind, 0.0) >= dominant_scores.get(event_label, 0.0) * 0.8:
            event_label = peak_kind

    return score, {
        "window_observations": len(ordered),
        "coverage_ratio": round(coverage_ratio, 3),
        "observation_density": round(observation_density, 3),
        "visibility_score": round(visibility_score, 2),
        "continuity_score": round(continuity_score, 2),
        "activity_score": round(activity_score, 2),
        "peak_motion_score": round(peak_motion_score, 2),
        "interaction_score": round(interaction_score, 2),
        "pose_change_score": round(pose_change_score, 2),
        "transition_score": round(transition_score, 2),
        "quality_gate": round(quality_gate, 2),
        "excitement_score": round(excitement_score, 2),
        "strategy_name": strategy_name,
        "strategy_score": round(strategy_score, 2),
        "strategy_interaction_score": round(strategy_scores["interaction"], 2),
        "strategy_activity_score": round(strategy_scores["activity"], 2),
        "strategy_transition_score": round(strategy_scores["transition"], 2),
        "strategy_balanced_score": round(strategy_scores["balanced"], 2),
        "event_peak_sec": round(event_peak_sec, 3),
        "event_label": event_label,
        "selection_reason": "highest_multi_strategy_highlight_score",
        "mean_speed_px_s": round(mean_speed, 3),
        "peak_speed_px_s": round(peak_speed, 3),
        "pose_change_ratio": round(pose_change_ratio, 3),
        "direction_change_ratio": round(direction_change_ratio, 3),
    }


def _select_best_candidate(
    child: Child,
    score_date: date,
    duration_sec: float,
    rows: list[tuple[Observation, Video]],
    interaction_lookup: dict[tuple[int, int, int], int],
) -> _Candidate:
    by_video: dict[int, list[Observation]] = defaultdict(list)
    videos: dict[int, Video] = {}
    for obs, video in rows:
        by_video[obs.video_id].append(obs)
        videos[video.id] = video

    best: _Candidate | None = None
    step_sec = 1.0
    for video_id, obs_list in by_video.items():
        ordered = sorted(obs_list, key=lambda obs: obs.timestamp_sec)
        video = videos[video_id]
        if not ordered:
            continue
        max_ts = ordered[-1].timestamp_sec
        start = max(0.0, ordered[0].timestamp_sec)
        while start <= max_ts:
            end = start + duration_sec
            window_obs = [obs for obs in ordered if start <= obs.timestamp_sec < end]
            score, evidence = _window_score(child.id, video, window_obs, interaction_lookup, duration_sec)
            if window_obs:
                event_peak_sec = float(evidence.get("event_peak_sec", start + (duration_sec / 2.0)))
                adjusted_start = max(0.0, min(event_peak_sec - duration_sec * 0.35, max(0.0, max_ts - duration_sec)))
                adjusted_end = adjusted_start + duration_sec
                evidence["window_start_sec"] = round(start, 3)
                evidence["window_end_sec"] = round(end, 3)
                evidence["clip_start_sec"] = round(adjusted_start, 3)
                evidence["clip_end_sec"] = round(adjusted_end, 3)
                candidate = _Candidate(video=video, start_sec=adjusted_start, end_sec=adjusted_end, score=score, evidence=evidence)
                if best is None or candidate.score > best.score:
                    best = candidate
            start += step_sec

    if best is None:
        raise ValueError(f"No highlight candidate found for {child.code} on {score_date}")
    return best


def _draw_overlay(
    frame: np.ndarray,
    overlays: list[Observation],
    child_code: str,
    strategy_name: str,
    event_label: str,
    highlight_score: float,
) -> None:
    for obs in overlays:
        x1, y1, x2, y2 = map(int, [obs.bbox_x1, obs.bbox_y1, obs.bbox_x2, obs.bbox_y2])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (72, 181, 255), 2)
        label = f"{child_code} | {obs.confidence:.2f}"
        cv2.putText(
            frame,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    banner = f"{child_code} | {strategy_name} | {event_label} | {highlight_score:.1f}"
    cv2.putText(
        frame,
        banner,
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def _render_highlight(
    child: Child,
    candidate: _Candidate,
    overlays: list[Observation],
    duration_sec: float,
    with_overlay: bool,
) -> tuple[str | None, str | None]:
    source_path = Path(candidate.video.source_path)
    if not source_path.exists():
        raise FileNotFoundError(f"Source video not found: {source_path}")

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open source video: {source_path}")

    fps = float(candidate.video.fps if candidate.video.fps > 0 else 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(f"Unable to determine size for source video: {source_path}")

    settings.output_video_dir.mkdir(parents=True, exist_ok=True)
    highlight_dir = settings.output_video_dir / "highlights"
    highlight_dir.mkdir(parents=True, exist_ok=True)
    output_path = highlight_dir / f"{candidate.video.capture_date}_{child.code}_highlight_{int(duration_sec)}s.mp4"

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to create highlight video: {output_path}")

    overlays_by_frame: dict[int, list[Observation]] = defaultdict(list)
    for obs in overlays:
        overlays_by_frame[obs.frame_index].append(obs)

    start_frame = max(0, int(round(candidate.start_sec * fps)))
    end_frame = max(start_frame + 1, int(round(candidate.end_sec * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frame_idx = start_frame

    try:
        while frame_idx < end_frame:
            ok, frame = cap.read()
            if not ok:
                break
            if with_overlay:
                _draw_overlay(
                    frame,
                    overlays_by_frame.get(frame_idx, []),
                    child.code,
                    str(candidate.evidence.get("strategy_name", "balanced")),
                    str(candidate.evidence.get("event_label", "highlight")),
                    candidate.score,
                )
            writer.write(frame)
            frame_idx += 1
    finally:
        writer.release()
        cap.release()

    return str(output_path), f"/output_videos/highlights/{output_path.name}"


def generate_highlight_for_child_code(
    db: Session,
    child_code: str,
    score_date: date,
    duration_sec: float = 10.0,
    with_overlay: bool = True,
) -> HighlightResult:
    child = db.query(Child).filter(Child.code == child_code.upper()).one_or_none()
    if child is None:
        raise ValueError(f"Child code not found: {child_code}")

    stmt = (
        select(Observation, Video)
        .join(Video, Observation.video_id == Video.id)
        .where(Observation.child_id == child.id, Video.capture_date == score_date)
        .order_by(Observation.video_id, Observation.frame_index)
    )
    rows = db.execute(stmt).all()
    if not rows:
        raise ValueError(f"No observations for {child.code} on {score_date}")

    interaction_lookup = _build_interaction_lookup(rows)
    candidate = _select_best_candidate(child, score_date, duration_sec, rows, interaction_lookup)
    overlays = [
        obs
        for obs, video in rows
        if (
            obs.child_id == child.id
            and video.id == candidate.video.id
            and candidate.start_sec <= obs.timestamp_sec < candidate.end_sec
        )
    ]

    daily_score = (
        db.query(DailyScore)
        .filter(DailyScore.child_id == child.id, DailyScore.score_date == score_date)
        .one_or_none()
    )
    output_video_path, output_video_url = _render_highlight(child, candidate, overlays, duration_sec, with_overlay)
    evidence = dict(candidate.evidence)
    evidence["with_overlay"] = with_overlay
    if daily_score is not None:
        evidence["daily_focus"] = round(daily_score.focus, 2)
        evidence["daily_stability"] = round(daily_score.stability, 2)
        evidence["daily_interaction"] = round(daily_score.interaction, 2)
        evidence["daily_activity"] = round(daily_score.activity, 2)
        evidence["daily_adaptability"] = round(daily_score.adaptability, 2)

    return HighlightResult(
        child_id=child.id,
        child_code=child.code,
        score_date=score_date,
        duration_sec=duration_sec,
        video_id=candidate.video.id,
        source_path=candidate.video.source_path,
        clip_start_sec=candidate.start_sec,
        clip_end_sec=min(candidate.end_sec, candidate.start_sec + duration_sec),
        highlight_score=candidate.score,
        output_video_path=output_video_path,
        output_video_url=output_video_url,
        evidence=evidence,
    )


def upsert_highlight_for_child_code(
    db: Session,
    child_code: str,
    score_date: date,
    duration_sec: float = 10.0,
    with_overlay: bool = True,
) -> HighlightResult:
    result = generate_highlight_for_child_code(
        db=db,
        child_code=child_code,
        score_date=score_date,
        duration_sec=duration_sec,
        with_overlay=with_overlay,
    )
    row = (
        db.query(HighlightClip)
        .filter(HighlightClip.child_id == result.child_id, HighlightClip.score_date == score_date)
        .one_or_none()
    )
    if row is None:
        row = HighlightClip(
            child_id=result.child_id,
            video_id=result.video_id,
            score_date=result.score_date,
            duration_sec=result.duration_sec,
            clip_start_sec=result.clip_start_sec,
            clip_end_sec=result.clip_end_sec,
            highlight_score=result.highlight_score,
            source_path=result.source_path,
            output_video_path=result.output_video_path,
            output_video_url=result.output_video_url,
            evidence=result.evidence,
        )
        db.add(row)
    else:
        row.video_id = result.video_id
        row.duration_sec = result.duration_sec
        row.clip_start_sec = result.clip_start_sec
        row.clip_end_sec = result.clip_end_sec
        row.highlight_score = result.highlight_score
        row.source_path = result.source_path
        row.output_video_path = result.output_video_path
        row.output_video_url = result.output_video_url
        row.evidence = result.evidence
    db.flush()
    return result


def generate_highlights_for_date(
    db: Session,
    score_date: date,
    duration_sec: float = 10.0,
    with_overlay: bool = True,
) -> HighlightBatchResult:
    rows = (
        db.query(Child.code)
        .join(Observation, Observation.child_id == Child.id)
        .join(Video, Observation.video_id == Video.id)
        .filter(Video.capture_date == score_date)
        .distinct()
        .order_by(Child.code.asc())
        .all()
    )
    child_codes = [code for (code,) in rows]

    results: list[HighlightResult] = []
    errors: list[HighlightGenerateError] = []
    for child_code in child_codes:
        try:
            result = upsert_highlight_for_child_code(
                db=db,
                child_code=child_code,
                score_date=score_date,
                duration_sec=duration_sec,
                with_overlay=with_overlay,
            )
            results.append(result)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            errors.append(HighlightGenerateError(child_code=child_code, error=str(exc)))

    db.commit()
    return HighlightBatchResult(
        score_date=score_date,
        duration_sec=duration_sec,
        with_overlay=with_overlay,
        results=results,
        errors=errors,
    )


def get_highlight_for_child_and_date(db: Session, child_id: int, score_date: date) -> HighlightResult | None:
    row = (
        db.query(HighlightClip, Child)
        .join(Child, HighlightClip.child_id == Child.id)
        .filter(HighlightClip.child_id == child_id, HighlightClip.score_date == score_date)
        .one_or_none()
    )
    if row is None:
        return None
    clip, child = row
    return HighlightResult(
        child_id=child.id,
        child_code=child.code,
        score_date=clip.score_date,
        duration_sec=clip.duration_sec,
        video_id=clip.video_id,
        source_path=clip.source_path,
        clip_start_sec=clip.clip_start_sec,
        clip_end_sec=clip.clip_end_sec,
        highlight_score=clip.highlight_score,
        output_video_path=clip.output_video_path,
        output_video_url=clip.output_video_url,
        evidence=clip.evidence,
    )


def list_highlights_for_date(db: Session, score_date: date) -> list[HighlightResult]:
    rows = (
        db.query(HighlightClip, Child)
        .join(Child, HighlightClip.child_id == Child.id)
        .filter(HighlightClip.score_date == score_date)
        .order_by(Child.code.asc())
        .all()
    )
    return [
        HighlightResult(
            child_id=child.id,
            child_code=child.code,
            score_date=clip.score_date,
            duration_sec=clip.duration_sec,
            video_id=clip.video_id,
            source_path=clip.source_path,
            clip_start_sec=clip.clip_start_sec,
            clip_end_sec=clip.clip_end_sec,
            highlight_score=clip.highlight_score,
            output_video_path=clip.output_video_path,
            output_video_url=clip.output_video_url,
            evidence=clip.evidence,
        )
        for clip, child in rows
    ]
