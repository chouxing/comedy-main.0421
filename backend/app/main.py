from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .api.routes import router as api_router
from .config import settings
from .db import init_db

app = FastAPI(
    title="Kids Vision Tracker",
    description="Video ingest -> child ID re-identification -> daily five-force scoring",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup() -> None:
    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    settings.snapshot_dir.mkdir(parents=True, exist_ok=True)
    settings.input_video_dir.mkdir(parents=True, exist_ok=True)
    settings.output_video_dir.mkdir(parents=True, exist_ok=True)
    init_db()


app.include_router(api_router)

static_dir = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")
app.mount("/media", StaticFiles(directory=settings.storage_dir), name="media")
app.mount("/output_videos", StaticFiles(directory=settings.output_video_dir), name="output_videos")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(static_dir / "index.html")


@app.get("/line", include_in_schema=False)
def line_page() -> FileResponse:
    return FileResponse(static_dir / "line.html")
