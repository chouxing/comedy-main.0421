from collections import defaultdict
from datetime import date

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import settings
from ..models import DailyScore, Observation, Video


def _clip_100(value: float) -> float:
    return float(max(0.0, min(100.0, value)))


def _center(obs: Observation) -> tuple[float, float]:
    return ((obs.bbox_x1 + obs.bbox_x2) / 2.0, (obs.bbox_y1 + obs.bbox_y2) / 2.0)


def _area(obs: Observation) -> float:
    return max(1.0, (obs.bbox_x2 - obs.bbox_x1) * (obs.bbox_y2 - obs.bbox_y1))


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-8:
        return 0.0
    cosine = float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _activity_level(activity_count: int) -> str:
    if activity_count < settings.activity_count_low_threshold:
        return "Low"
    if activity_count < settings.activity_count_medium_threshold:
        return "Medium"
    return "High"


def _relative_level(value: float, max_value: float) -> str:
    if max_value <= 0.0:
        return "Low"
    if value < max_value * 0.33:
        return "Low"
    if value < max_value * 0.66:
        return "Medium"
    return "High"


def _series_mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _series_std(values: list[float]) -> float:
    return float(np.std(values)) if values else 0.0


def _extract_pose_value(obs: Observation, key: str) -> float | None:
    pose = obs.pose_angles or {}
    value = pose.get(key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalized_distance(a: np.ndarray, b: np.ndarray) -> float:
    weights = np.array([1.0, 1.0, 1.0, 0.7, 0.8, 0.7, 0.9], dtype=np.float32)
    scaled = (a - b) * weights
    return float(np.linalg.norm(scaled) / max(1e-6, np.linalg.norm(weights)) * 100.0)


def _window_state_features(
    window_obs: list[Observation],
    fps: float,
    interaction_lookup: dict[tuple[int, int], int],
) -> dict[str, float] | None:
    if not window_obs:
        return None

    ordered = sorted(window_obs, key=lambda obs: obs.frame_index)
    speeds: list[float] = []
    direction_changes: list[float] = []
    area_change_ratios: list[float] = []
    prev_motion: np.ndarray | None = None

    for prev, curr in zip(ordered, ordered[1:]):
        dt = max(1e-3, curr.timestamp_sec - prev.timestamp_sec)
        delta = np.array(_center(curr)) - np.array(_center(prev))
        speeds.append(float(np.linalg.norm(delta) / dt))
        if np.linalg.norm(delta) > 1e-6:
            if prev_motion is not None and np.linalg.norm(prev_motion) > 1e-6:
                direction_changes.append(_angle_deg(prev_motion, delta))
            prev_motion = delta
        prev_area = _area(prev)
        curr_area = _area(curr)
        area_change_ratios.append(abs(curr_area - prev_area) / max(prev_area, curr_area, 1.0))

    mean_speed = _series_mean(speeds)
    std_speed = _series_std(speeds)
    low_motion_ratio = float(np.mean(np.array(speeds) <= settings.focus_low_speed_px_s)) if speeds else 1.0
    high_motion_ratio = float(np.mean(np.array(speeds) > settings.default_focus_speed_px_s)) if speeds else 0.0
    direction_change_ratio = (
        float(np.mean(np.array(direction_changes) >= settings.focus_direction_change_deg))
        if direction_changes
        else 0.0
    )
    mean_area_change_ratio = _series_mean(area_change_ratios)
    frame_ids = [obs.frame_index for obs in ordered]
    span = max(frame_ids) - min(frame_ids) + 1 if frame_ids else 1
    continuity = len(set(frame_ids)) / max(1, span)
    speed_consistency = 1.0 - min(1.0, std_speed / 80.0)
    direction_stability = 1.0 - direction_change_ratio
    posture_stability = 1.0 - min(1.0, mean_area_change_ratio / settings.focus_area_change_ratio)
    behavior_stability = 0.7 * low_motion_ratio + 0.3 * (1.0 - high_motion_ratio)
    stability_proxy = (
        0.35 * speed_consistency
        + 0.30 * continuity
        + 0.20 * direction_stability
        + 0.15 * posture_stability
    )
    interaction_ratio = float(
        np.mean([interaction_lookup.get((obs.video_id, obs.frame_index), 0) for obs in ordered])
    )
    vector = np.array(
        [
            min(1.0, mean_speed / 70.0),
            behavior_stability,
            stability_proxy,
            interaction_ratio,
            min(1.0, mean_speed / 70.0),
            direction_change_ratio,
            continuity,
        ],
        dtype=np.float32,
    )
    return {
        "continuity": float(continuity),
        "stability_proxy": float(stability_proxy),
        "vector": vector,
    }


def _compute_adaptability(
    obs_list: list[Observation],
    fps_by_video: dict[int, float],
    interaction_frame_lookup_by_child: dict[int, dict[tuple[int, int], int]],
) -> tuple[float, dict[str, float | int]]:
    window_sec = max(1.0, settings.adaptability_window_sec)
    horizon = max(1, settings.adaptability_horizon_windows)
    transition_threshold = settings.adaptability_transition_threshold
    settle_threshold = settings.adaptability_settle_threshold

    windows: list[dict[str, float | np.ndarray]] = []
    grouped: dict[tuple[int, int], list[Observation]] = defaultdict(list)
    for obs in obs_list:
        window_idx = int(obs.timestamp_sec // window_sec)
        grouped[(obs.video_id, window_idx)].append(obs)

    interaction_lookup = interaction_frame_lookup_by_child.get(obs_list[0].child_id, {}) if obs_list else {}
    for (video_id, window_idx), window_obs in sorted(grouped.items()):
        features = _window_state_features(window_obs, fps_by_video.get(video_id, 30.0), interaction_lookup)
        if features is None:
            continue
        features["video_id"] = float(video_id)
        features["window_idx"] = float(window_idx)
        windows.append(features)

    if len(windows) < 2:
        base_continuity = _series_mean([float(window["continuity"]) for window in windows])
        base_stability = _series_mean([float(window["stability_proxy"]) for window in windows])
        score = _clip_100(100.0 * (0.50 * base_stability + 0.50 * base_continuity))
        return score, {
            "adaptability_transition_count": 0,
            "adaptability_adjustment_speed": round(base_stability, 3),
            "adaptability_post_transition_stability": round(base_stability, 3),
            "adaptability_state_consistency": round(base_continuity, 3),
            "adaptability_continuity_after_transition": round(base_continuity, 3),
        }

    transition_indices: list[int] = []
    transition_scores: list[float] = []
    for idx in range(1, len(windows)):
        distance = _normalized_distance(
            windows[idx]["vector"],  # type: ignore[arg-type]
            windows[idx - 1]["vector"],  # type: ignore[arg-type]
        )
        transition_scores.append(distance)
        if distance >= transition_threshold:
            transition_indices.append(idx)

    if not transition_indices:
        mean_transition = _series_mean(transition_scores)
        transition_control = max(0.0, 1.0 - min(1.0, mean_transition / max(1.0, transition_threshold)))
        base_continuity = _series_mean([float(window["continuity"]) for window in windows])
        base_stability = _series_mean([float(window["stability_proxy"]) for window in windows])
        score = _clip_100(100.0 * (0.40 * transition_control + 0.30 * base_stability + 0.30 * base_continuity))
        return score, {
            "adaptability_transition_count": 0,
            "adaptability_adjustment_speed": round(transition_control, 3),
            "adaptability_post_transition_stability": round(base_stability, 3),
            "adaptability_state_consistency": round(transition_control, 3),
            "adaptability_continuity_after_transition": round(base_continuity, 3),
        }

    adjustment_speeds: list[float] = []
    post_transition_stabilities: list[float] = []
    state_consistencies: list[float] = []
    continuity_after_transitions: list[float] = []

    for idx in transition_indices:
        future_windows = windows[idx : idx + horizon]
        if not future_windows:
            continue
        target_center = np.mean([window["vector"] for window in future_windows], axis=0)  # type: ignore[arg-type]
        future_distances = [
            _normalized_distance(window["vector"], target_center)  # type: ignore[arg-type]
            for window in future_windows
        ]
        settle_index = next((i for i, dist in enumerate(future_distances) if dist <= settle_threshold), None)
        if settle_index is None:
            adjustment_speed = 0.0
        elif horizon <= 1:
            adjustment_speed = 1.0
        else:
            adjustment_speed = max(0.0, 1.0 - (settle_index / float(horizon - 1)))
        post_transition_stability = max(
            0.0,
            1.0 - min(1.0, _series_std(future_distances) / max(1.0, settle_threshold)),
        )
        state_consistency = max(
            0.0,
            1.0 - min(1.0, _series_mean(future_distances) / max(1.0, transition_threshold)),
        )
        continuity_after = _series_mean([float(window["continuity"]) for window in future_windows])

        adjustment_speeds.append(adjustment_speed)
        post_transition_stabilities.append(post_transition_stability)
        state_consistencies.append(state_consistency)
        continuity_after_transitions.append(continuity_after)

    adjustment_speed = _series_mean(adjustment_speeds)
    post_transition_stability = _series_mean(post_transition_stabilities)
    state_consistency = _series_mean(state_consistencies)
    continuity_after_transition = _series_mean(continuity_after_transitions)
    score = _clip_100(
        100.0
        * (
            0.35 * adjustment_speed
            + 0.35 * post_transition_stability
            + 0.20 * state_consistency
            + 0.10 * continuity_after_transition
        )
    )
    return score, {
        "adaptability_transition_count": len(transition_indices),
        "adaptability_adjustment_speed": round(adjustment_speed, 3),
        "adaptability_post_transition_stability": round(post_transition_stability, 3),
        "adaptability_state_consistency": round(state_consistency, 3),
        "adaptability_continuity_after_transition": round(continuity_after_transition, 3),
    }


def recompute_scores_for_date(db: Session, score_date: date) -> int:
    stmt = (
        select(Observation, Video)
        .join(Video, Observation.video_id == Video.id)
        .where(Video.capture_date == score_date)
        .order_by(Observation.child_id, Observation.video_id, Observation.frame_index)
    )
    rows = db.execute(stmt).all()
    if not rows:
        return 0

    child_obs: dict[int, list[Observation]] = defaultdict(list)
    frame_groups: dict[tuple[int, int], list[Observation]] = defaultdict(list)
    for obs, _ in rows:
        child_obs[obs.child_id].append(obs)
        frame_groups[(obs.video_id, obs.frame_index)].append(obs)

    interaction_hits: dict[int, int] = defaultdict(int)
    interaction_hits_by_child_video: dict[tuple[int, int], int] = defaultdict(int)
    interaction_frame_lookup_by_child: dict[int, dict[tuple[int, int], int]] = defaultdict(dict)
    appearance_frames: dict[int, int] = defaultdict(int)
    fps_by_video: dict[int, float] = {}
    for group in frame_groups.values():
        for obs in group:
            appearance_frames[obs.child_id] += 1
            c1 = _center(obs)
            close = False
            for other in group:
                if other.child_id == obs.child_id:
                    continue
                c2 = _center(other)
                if np.linalg.norm(np.array(c1) - np.array(c2)) <= settings.interaction_distance_px:
                    close = True
                    break
            if close:
                interaction_hits[obs.child_id] += 1
                interaction_hits_by_child_video[(obs.child_id, obs.video_id)] += 1
                interaction_frame_lookup_by_child[obs.child_id][(obs.video_id, obs.frame_index)] = 1
    for _, video in rows:
        fps_by_video[video.id] = float(video.fps if video.fps and video.fps > 0 else 30.0)
    interaction_seconds_by_child: dict[int, float] = defaultdict(float)
    for (child_id, video_id), hit_count in interaction_hits_by_child_video.items():
        interaction_seconds_by_child[child_id] += hit_count / max(1e-6, fps_by_video.get(video_id, 30.0))
    max_interaction_seconds = max(interaction_seconds_by_child.values(), default=0.0)

    updated = 0
    for child_id, obs_list in child_obs.items():
        obs_list.sort(key=lambda x: (x.video_id, x.frame_index))

        speeds: list[float] = []
        direction_changes: list[float] = []
        area_change_ratios: list[float] = []
        continuity_parts: list[float] = []
        activity_angle_changes = 0
        valid_pose_pairs = 0
        torso_tilt_values: list[float] = []
        shoulder_tilt_values: list[float] = []
        hip_tilt_values: list[float] = []
        torso_upright_values: list[float] = []
        head_offset_x_values: list[float] = []
        pose_body_center_speeds: list[float] = []
        torso_delta_count = 0
        torso_calm_count = 0
        frames_by_video: dict[int, list[int]] = defaultdict(list)
        last_by_video: dict[int, Observation] = {}
        last_motion_by_video: dict[int, np.ndarray] = {}
        last_pose_angles_by_video: dict[int, dict[str, float]] = {}

        for obs in obs_list:
            frames_by_video[obs.video_id].append(obs.frame_index)
            prev = last_by_video.get(obs.video_id)
            if prev is not None:
                dt = max(1e-3, obs.timestamp_sec - prev.timestamp_sec)
                p1 = np.array(_center(prev))
                p2 = np.array(_center(obs))
                delta = p2 - p1
                speed = float(np.linalg.norm(delta) / dt)
                speeds.append(speed)

                if np.linalg.norm(delta) > 1e-6:
                    prev_motion = last_motion_by_video.get(obs.video_id)
                    if prev_motion is not None and np.linalg.norm(prev_motion) > 1e-6:
                        direction_changes.append(_angle_deg(prev_motion, delta))
                    last_motion_by_video[obs.video_id] = delta

                prev_area = _area(prev)
                curr_area = _area(obs)
                area_change_ratios.append(abs(curr_area - prev_area) / max(prev_area, curr_area, 1.0))

            current_pose_angles = obs.pose_angles or {}
            prev_pose_angles = last_pose_angles_by_video.get(obs.video_id, {})
            if current_pose_angles and prev_pose_angles:
                for limb, current_angle in current_pose_angles.items():
                    prev_angle = prev_pose_angles.get(limb)
                    if prev_angle is None:
                        continue
                    valid_pose_pairs += 1
                    if abs(float(current_angle) - float(prev_angle)) > settings.pose_angle_change_deg:
                        activity_angle_changes += 1
                curr_torso = current_pose_angles.get("torso_tilt")
                prev_torso = prev_pose_angles.get("torso_tilt")
                if curr_torso is not None and prev_torso is not None:
                    torso_delta_count += 1
                    if abs(float(curr_torso) - float(prev_torso)) <= settings.pose_focus_torso_delta_deg:
                        torso_calm_count += 1
                curr_center_x = current_pose_angles.get("body_center_x")
                curr_center_y = current_pose_angles.get("body_center_y")
                prev_center_x = prev_pose_angles.get("body_center_x")
                prev_center_y = prev_pose_angles.get("body_center_y")
                if None not in (curr_center_x, curr_center_y, prev_center_x, prev_center_y):
                    dt = max(1e-3, obs.timestamp_sec - prev.timestamp_sec) if prev is not None else 1e-3
                    delta_center = np.array(
                        [float(curr_center_x) - float(prev_center_x), float(curr_center_y) - float(prev_center_y)]
                    )
                    pose_body_center_speeds.append(float(np.linalg.norm(delta_center) / dt))
            if current_pose_angles:
                torso_tilt = current_pose_angles.get("torso_tilt")
                if torso_tilt is not None:
                    torso_tilt_values.append(float(torso_tilt))
                    torso_upright_values.append(max(0.0, 1.0 - min(1.0, abs(float(torso_tilt)) / settings.pose_upright_torso_deg)))
                shoulder_tilt = current_pose_angles.get("shoulder_tilt")
                if shoulder_tilt is not None:
                    shoulder_tilt_values.append(float(shoulder_tilt))
                hip_tilt = current_pose_angles.get("hip_tilt")
                if hip_tilt is not None:
                    hip_tilt_values.append(float(hip_tilt))
                head_offset_x = current_pose_angles.get("head_offset_x")
                if head_offset_x is not None:
                    head_offset_x_values.append(float(head_offset_x))
                last_pose_angles_by_video[obs.video_id] = current_pose_angles
            last_by_video[obs.video_id] = obs

        for _, frames in frames_by_video.items():
            if not frames:
                continue
            span = max(frames) - min(frames) + 1
            density = len(set(frames)) / max(1, span)
            continuity_parts.append(float(density))

        mean_speed = float(np.mean(speeds)) if speeds else 0.0
        std_speed = float(np.std(speeds)) if speeds else 0.0
        mean_detection_confidence = float(np.mean([obs.confidence for obs in obs_list])) if obs_list else 0.0
        continuity = float(np.mean(continuity_parts)) if continuity_parts else 0.0
        low_motion_ratio = float(np.mean(np.array(speeds) <= settings.focus_low_speed_px_s)) if speeds else 0.0
        high_motion_ratio = float(np.mean(np.array(speeds) > settings.default_focus_speed_px_s)) if speeds else 0.0
        direction_change_ratio = (
            float(np.mean(np.array(direction_changes) >= settings.focus_direction_change_deg))
            if direction_changes
            else 0.0
        )
        mean_area_change_ratio = float(np.mean(area_change_ratios)) if area_change_ratios else 0.0
        pose_body_center_speed_mean = _series_mean(pose_body_center_speeds)
        torso_tilt_std = _series_std(torso_tilt_values)
        shoulder_tilt_std = _series_std(shoulder_tilt_values)
        hip_tilt_std = _series_std(hip_tilt_values)
        head_offset_x_std = _series_std(head_offset_x_values)
        torso_calm_ratio = torso_calm_count / max(1, torso_delta_count)
        torso_upright_ratio = _series_mean(torso_upright_values)

        pose_activity_available = activity_angle_changes > 0 or valid_pose_pairs > 0
        if pose_activity_available:
            activity_raw = float(activity_angle_changes)
            activity = _clip_100(
                (activity_raw / max(1, settings.activity_count_medium_threshold)) * 100.0
            )
        else:
            activity_raw = mean_speed
            activity = _clip_100((mean_speed / 70.0) * 100.0)
        speed_consistency = 1.0 - min(1.0, std_speed / 80.0)
        movement_composure = 1.0 - direction_change_ratio
        posture_consistency = 1.0 - min(1.0, mean_area_change_ratio / settings.focus_area_change_ratio)
        sustained_attention = 0.7 * low_motion_ratio + 0.3 * (1.0 - high_motion_ratio)
        sample_adequacy = min(1.0, len(obs_list) / max(1, settings.score_confidence_reference_samples))
        pose_upright_score = max(0.0, 1.0 - min(1.0, torso_tilt_std / settings.pose_stability_torso_delta_deg))
        shoulder_balance = max(0.0, 1.0 - min(1.0, shoulder_tilt_std / settings.pose_shoulder_tilt_stable_deg))
        hip_balance = max(0.0, 1.0 - min(1.0, hip_tilt_std / settings.pose_hip_tilt_stable_deg))
        pose_center_control = max(0.0, 1.0 - min(1.0, pose_body_center_speed_mean / 45.0))
        head_stillness = max(0.0, 1.0 - min(1.0, head_offset_x_std / 20.0))
        pose_stability_available = bool(torso_tilt_values or shoulder_tilt_values or hip_tilt_values)
        direction_stability = movement_composure
        pose_posture_stability = float(
            np.mean([pose_upright_score, shoulder_balance, hip_balance])
        ) if pose_stability_available else posture_consistency
        posture_stability = pose_posture_stability if pose_stability_available else posture_consistency
        behavior_stability = sustained_attention

        stability = _clip_100(
            100.0
            * (
                0.35 * speed_consistency
                + 0.30 * continuity
                + 0.20 * direction_stability
                + 0.15 * posture_stability
            )
        )
        focus = _clip_100(
            100.0
            * (
                0.35 * behavior_stability
                + 0.25 * continuity
                + 0.20 * direction_stability
                + 0.20 * posture_stability
            )
        )
        score_confidence = _clip_100(
            100.0 * (0.40 * mean_detection_confidence + 0.35 * continuity + 0.25 * sample_adequacy)
        )

        interaction_total = appearance_frames.get(child_id, 0)
        interaction_frames = interaction_hits.get(child_id, 0)
        interaction = _clip_100((interaction_frames / max(1, interaction_total)) * 100.0)
        interaction_seconds = float(interaction_seconds_by_child.get(child_id, 0.0))
        interaction_level = _relative_level(interaction_seconds, max_interaction_seconds)
        adaptability, adaptability_evidence = _compute_adaptability(
            obs_list=obs_list,
            fps_by_video=fps_by_video,
            interaction_frame_lookup_by_child=interaction_frame_lookup_by_child,
        )
        activity_balance = _clip_100(100.0 - abs(activity - 55.0) * 1.5)
        learning = round(adaptability, 2)

        evidence = {
            "observation_count": len(obs_list),
            "mean_detection_confidence": round(mean_detection_confidence, 3),
            "mean_speed_px_s": round(mean_speed, 3),
            "std_speed_px_s": round(std_speed, 3),
            "continuity": round(continuity, 3),
            "low_motion_ratio": round(low_motion_ratio, 3),
            "interaction_hits": interaction_frames,
            "interaction_total_frames": interaction_total,
            "interaction_seconds": round(interaction_seconds, 3),
            "interaction_level": interaction_level,
            "adaptability_source": "window_transition_auto_segmentation",
            "high_motion_ratio": round(high_motion_ratio, 3),
            "direction_change_ratio": round(direction_change_ratio, 3),
            "mean_area_change_ratio": round(mean_area_change_ratio, 3),
            "activity_source": "pose_angle_change" if pose_activity_available else "bbox_speed_fallback",
            "activity_angle_change_count": activity_angle_changes,
            "activity_pose_pair_count": valid_pose_pairs,
            "activity_level": _activity_level(int(round(activity_raw))) if pose_activity_available else "Fallback",
            "focus_source": "behavioral_attention_formula",
            "behavior_stability": round(behavior_stability, 3),
            "stability_source": "daily_stability_formula",
            "direction_stability": round(direction_stability, 3),
            "posture_stability": round(posture_stability, 3),
            "posture_stability_source": "pose_posture" if pose_stability_available else "bbox_area_fallback",
            "torso_tilt_std": round(torso_tilt_std, 3),
            "shoulder_tilt_std": round(shoulder_tilt_std, 3),
            "hip_tilt_std": round(hip_tilt_std, 3),
            "head_stillness": round(head_stillness, 3),
            "pose_center_control": round(pose_center_control, 3),
            "speed_consistency": round(speed_consistency, 3),
            "movement_composure": round(movement_composure, 3),
            "posture_consistency": round(posture_consistency, 3),
            "sustained_attention": round(sustained_attention, 3),
            "sample_adequacy": round(sample_adequacy, 3),
            "score_confidence": round(score_confidence, 2),
        }
        evidence.update(adaptability_evidence)

        score = db.query(DailyScore).filter_by(child_id=child_id, score_date=score_date).one_or_none()
        if score is None:
            score = DailyScore(
                child_id=child_id,
                score_date=score_date,
                focus=round(focus, 2),
                stability=round(stability, 2),
                interaction=round(interaction, 2),
                activity=round(activity, 2),
                adaptability=round(adaptability, 2),
                learning=round(learning, 2),
                evidence=evidence,
            )
            db.add(score)
        else:
            score.focus = round(focus, 2)
            score.stability = round(stability, 2)
            score.interaction = round(interaction, 2)
            score.activity = round(activity, 2)
            score.adaptability = round(adaptability, 2)
            score.learning = round(learning, 2)
            score.evidence = evidence
        updated += 1

    db.flush()
    return updated
