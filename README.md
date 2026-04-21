# Kids Vision Tracker

Kids Vision Tracker is a FastAPI + React system for kindergarten video analysis.  
It supports:

- YOLO person detection
- ByteTrack short-term tracking
- appearance-based identity stitching
- daily five-force scoring
- annotated video export
- evidence and confidence reporting

## Folders

- Input videos: `input_videos/`
- Output videos: `output_videos/`
- Snapshots: `backend/storage/snapshots/`

## Setup

### 1. Python environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
```

### 2. Database

Edit `backend/.env`:

```env
DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:55432/kids_vision
DETECTOR_BACKEND=yolo
YOLO_MODEL_PATH=yolo11n.pt
YOLO_TRACKER=bytetrack.yaml
FRAME_STRIDE=8
MIN_TRACK_SAMPLES=10
SNAPSHOT_INTERVAL_SEC=0.5
SNAPSHOT_MAX_PER_CHILD=10
REID_MATCH_THRESHOLD=0.82
```

You can use PostgreSQL in Docker if needed.

### 3. Start backend

From project root:

```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Open:

- Dashboard: `http://127.0.0.1:8000`
- Parent page: `http://127.0.0.1:8000/line`

## Usage

1. Put a test video into `input_videos/`
2. Open the dashboard
3. Set video path such as `input_videos/2026-03-23.mp4`
4. Start ingest
5. Review:
   - child IDs
   - radar scores
   - evidence metrics
   - annotated output video

## Current method summary

- Detection: YOLO person detection
- Tracking: ByteTrack
- Identity stitching:
  - appearance embedding
  - cosine similarity
  - margin-based matching
  - track quality scoring
  - identity confidence
- Focus / stability:
  - motion-based proxy metrics
  - continuity
  - direction change ratio
  - posture consistency
  - score confidence

## Key outputs

- `focus`
- `stability`
- `interaction`
- `activity`
- `learning`
- `score_confidence`
- annotated video
