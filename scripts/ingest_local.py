import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.db import SessionLocal, init_db
from app.services.video_ingest import ingest_video


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest local video into kids_vision DB.")
    parser.add_argument("video_path", help="video path")
    parser.add_argument("--date", dest="capture_date", default=None, help="YYYY-MM-DD")
    parser.add_argument("--detector", default="yolo", help="yolo (ByteTrack) or hog")
    parser.add_argument("--stride", type=int, default=None, help="frame stride")
    args = parser.parse_args()

    date_value = datetime.strptime(args.capture_date, "%Y-%m-%d").date() if args.capture_date else None

    init_db()
    with SessionLocal() as db:
        result = ingest_video(
            db,
            args.video_path,
            capture_date=date_value,
            detector_backend=args.detector,
            frame_stride=args.stride,
        )
        print(result.to_dict())


if __name__ == "__main__":
    main()
