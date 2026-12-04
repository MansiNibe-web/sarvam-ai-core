"""Manual end-to-end dubbing pipeline CLI runner.

Usage (from backend/ or repository root):
    python scripts/run_pipeline_cli.py <video.mp4> --targets hi en
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import uuid
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import get_settings  # noqa: E402
from app.core.database import SessionLocal, init_db  # noqa: E402
from app.core.languages import validate_source_language, validate_target_languages  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402
from app.models.project import Project  # noqa: E402
from app.services.dubbing_pipeline import (  # noqa: E402
    DubbingPipeline,
    output_filename_for_language,
)
from app.utils.file_utils import generate_project_id, get_project_storage_dir  # noqa: E402
from app.utils.media_utils import probe_media  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Phase 1 AI dubbing pipeline via CLI.")
    parser.add_argument("video_path", type=Path, help="Path to source Marathi MP4 video.")
    parser.add_argument("--source-lang", default="mr", help="Source language code (default: mr).")
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["hi", "en"],
        help="Target language codes (default: hi en).",
    )
    parser.add_argument("--tts-provider", default=None, help="Optional TTS provider override.")
    args = parser.parse_args()

    if not args.video_path.exists():
        print(f"[ERROR] Video file not found: {args.video_path}", file=sys.stderr)
        return 1

    settings = get_settings()
    if args.tts_provider:
        settings.TTS_PROVIDER = args.tts_provider
    configure_logging(settings.LOG_LEVEL)
    settings.ensure_storage_dirs()
    init_db()

    src_lang = validate_source_language(args.source_lang)
    target_langs = validate_target_languages(args.targets)

    media_info = probe_media(
        file_path=args.video_path,
        ffprobe_path=settings.FFPROBE_PATH,
        max_duration_sec=settings.MAX_VIDEO_DURATION_SEC,
        require_video=True,
        require_audio=True,
    )
    assert media_info.video is not None

    project_id = generate_project_id()
    upload_dir = get_project_storage_dir(settings, "uploads", project_id, create=True)
    stored_video = upload_dir / f"{uuid.uuid4().hex}{args.video_path.suffix.lower() or '.mp4'}"
    shutil.copy2(args.video_path, stored_video)

    with SessionLocal() as db:
        project = Project(
            project_id=project_id,
            original_filename=args.video_path.name,
            original_file_path=str(stored_video),
            source_language=src_lang,
            duration_sec=media_info.duration_sec,
            width=media_info.video.width,
            height=media_info.video.height,
            fps=media_info.video.fps,
            has_audio=True,
            file_size_bytes=stored_video.stat().st_size,
            status="uploaded",
        )
        db.add(project)
        db.commit()

    pipeline = DubbingPipeline(settings=settings)
    summary_rows: list[dict[str, str]] = []

    print(f"Project ID : {project_id}")
    print(f"Source     : {args.video_path} ({media_info.duration_sec:.2f}s)")
    print(f"Targets    : {', '.join(target_langs)}")
    print("-" * 72)

    for tgt in target_langs:
        lang_start = time.perf_counter()

        def _on_progress(step: str, progress: int, status: str, lang: str = tgt) -> None:
            print(f"[{lang}] {progress:3d}% | {step} ({status})")

        job = pipeline.run(project_id, tgt, progress_callback=_on_progress)
        elapsed = time.perf_counter() - lang_start

        sync_report_path = (
            settings.get_storage_dir("generated_audio", project_id, create=False)
            / tgt
            / "sync_report.json"
        )
        avg_stretch = "-"
        overflows = "-"
        if sync_report_path.exists():
            rep = json.loads(sync_report_path.read_text(encoding="utf-8"))
            avg_stretch = f"{rep.get('avg_stretch', 1.0):.3f}x"
            overflows = str(rep.get("overflow_count", 0))

        out_mp4 = (
            settings.get_storage_dir("outputs", project_id, create=False)
            / output_filename_for_language(tgt)
        )
        summary_rows.append(
            {
                "lang": tgt,
                "status": job.status,
                "elapsed": f"{elapsed:.1f}s",
                "stretch": avg_stretch,
                "overflows": overflows,
                "output": str(out_mp4) if out_mp4.exists() else (job.error_message or "N/A"),
            }
        )

    print("\n=== Dubbing Pipeline Summary ===")
    header = f"{'Lang':<6} | {'Status':<16} | {'Time':<8} | {'AvgStretch':<10} | {'Overflows':<9} | Output / Note"
    print(header)
    print("-" * len(header))
    for row in summary_rows:
        print(
            f"{row['lang']:<6} | {row['status']:<16} | {row['elapsed']:<8} | "
            f"{row['stretch']:<10} | {row['overflows']:<9} | {row['output']}"
        )

    transcript_path = settings.get_storage_dir("transcripts", project_id, create=False) / "transcript.json"
    print(f"\nTranscript : {transcript_path}")
    print(f"Storage    : {settings.storage_root()}")

    any_failed = any(r["status"] == "failed" for r in summary_rows)
    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
