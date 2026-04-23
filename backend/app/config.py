from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BASE_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "postgresql+psycopg://postgres:password@localhost:5432/comedy_db"
    storage_dir: Path = BASE_DIR / "storage"
    snapshot_dir: Path = BASE_DIR / "storage" / "snapshots"
    input_video_dir: Path = PROJECT_ROOT / "input_videos"
    output_video_dir: Path = PROJECT_ROOT / "output_videos"

    detector_backend: str = "yolo"
    yolo_model_path: str = "yolo11n.pt"
    yolo_pose_model_path: str = "yolo11n-pose.pt"
    yolo_tracker: str = "bytetrack.yaml"
    yolo_confidence: float = 0.30
    yolo_iou: float = 0.50
    yolo_imgsz: int = 960
    yolo_device: str | None = None
    frame_stride: int = 8
    min_track_samples: int = 10
    track_interpolation_max_gap_frames: int = 12
    track_smoothing_alpha: float = 0.65
    snapshot_interval_sec: float = 0.5
    snapshot_max_per_child: int = 10
    snapshot_expand_x: float = 0.30
    snapshot_expand_top: float = 0.45
    snapshot_expand_bottom: float = 0.25
    snapshot_max_size: int = 320
    reid_match_threshold: float = 0.82
    reid_margin_scale: float = 0.12
    reid_new_child_base_confidence: float = 0.55
    reid_quality_threshold_bonus: float = 0.06
    reid_prototype_blend: float = 0.28
    interaction_distance_px: float = 140.0
    pose_angle_change_deg: float = 15.0
    pose_focus_torso_delta_deg: float = 12.0
    pose_stability_torso_delta_deg: float = 10.0
    pose_shoulder_tilt_stable_deg: float = 12.0
    pose_hip_tilt_stable_deg: float = 10.0
    pose_upright_torso_deg: float = 18.0
    activity_count_low_threshold: int = 50
    activity_count_medium_threshold: int = 150
    adaptability_window_sec: float = 5.0
    adaptability_transition_threshold: float = 18.0
    adaptability_horizon_windows: int = 3
    adaptability_settle_threshold: float = 12.0
    auto_generate_highlights: bool = True
    highlight_duration_sec: float = 10.0
    highlight_with_overlay: bool = True
    focus_low_speed_px_s: float = 18.0
    default_focus_speed_px_s: float = 55.0
    focus_direction_change_deg: float = 50.0
    focus_area_change_ratio: float = 0.18
    score_confidence_reference_samples: int = 30


settings = Settings()
