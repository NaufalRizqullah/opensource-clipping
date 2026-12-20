#!/usr/bin/env python3
"""
scripts/run_upload.py — CLI Entry Point for YouTube Auto-Uploader & Scheduler

Usage (from the repository root):
    python scripts/run_upload.py                       # Defaults
    python scripts/run_upload.py --test-mode           # Only upload 1 video
    python scripts/run_upload.py --interval-hours 48
"""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="🚀 OpenSource Clipping — YouTube Auto-Uploader",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Run from the repository root. Relative file paths use the current working directory.",
    )

    p.add_argument("--token-file", default=".credentials/youtube_token.json",
                   help="Path to YouTube OAuth token (JSON format)")
    p.add_argument("--manifest-file", default="outputs/render_manifest.json",
                   help="Input manifest file from clipping pipeline")
    p.add_argument("--result-file", default="outputs/youtube_upload_results.json",
                   help="Output JSON trace file for upload responses")
    p.add_argument("--updated-manifest", default="outputs/render_manifest_uploaded.json",
                   help="Output upgraded manifest file")
    p.add_argument("--tz-name", default="Asia/Makassar",
                   help="Timezone for scheduling (IANA format)")
    p.add_argument("--interval-hours", type=int, default=24,
                   help="Delay interval between scheduled uploads (in hours)")
    p.add_argument("--start-local", default=None,
                   help="Manual start time bypass (format: YYYY-MM-DD HH:MM)")
    p.add_argument("--test-mode", action="store_true",
                   help="Only upload the FIRST item in the manifest for testing purposes")

    # Keep retired flags recognizable so old commands fail before uploading.
    safety_group = p.add_argument_group("Retired options")
    safety_group.add_argument(
        "--safety-config", default=None,
        help="No longer supported; the safety feature and its configuration were removed",
    )
    safety_group.add_argument(
        "--no-approval", action="store_true",
        help="No longer supported; the manual approval feature was removed",
    )

    return p


def main():
    parser = _build_parser()
    args = parser.parse_args(sys.argv[1:])

    if args.safety_config is not None or args.no_approval:
        parser.error(
            "--safety-config and --no-approval are no longer supported. "
            "The safety feature and its configuration were removed."
        )

    print("=" * 70)
    print("🚀 YouTube Uploader")
    print("=" * 70)

    # Ensure credentials dir exists
    creds_dir = os.path.dirname(args.token_file)
    if creds_dir:
        os.makedirs(creds_dir, exist_ok=True)

    if not os.path.exists(args.token_file):
        print(f"❌ ERROR: File kredensial tidak ditemukan di '{args.token_file}'.")
        print(f"   Mohon tempatkan file 'youtube_token.json' di dalam folder '{creds_dir}'.")
        sys.exit(1)

    from extension.uploader.youtube import upload_manifest_to_youtube

    upload_manifest_to_youtube(
        token_file=args.token_file,
        manifest_file=args.manifest_file,
        result_file=args.result_file,
        updated_manifest_file=args.updated_manifest,
        tz_name=args.tz_name,
        interval_hours=args.interval_hours,
        start_local=args.start_local,
        test_mode=args.test_mode,
    )

    print("\n✅ Proses upload YouTube selesai.")


if __name__ == "__main__":
    main()
