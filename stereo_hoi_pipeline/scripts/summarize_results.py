"""One summary for every recording result below a results folder in Google Cloud Storage.

Reads each ``<folder>/**/qa_report.json`` and writes, in the same formats as a batch:
  summary.csv  one row per recording (+ result_folder)
  sheet.csv    the reference QA sheet (one row per recording)
  detail.csv   one row per removed stretch
to ``<folder>/_summary/`` (or ``<folder>/_summary_<UTC time>/`` when that already exists: create-only,
nothing is overwritten or deleted).

Usage (from stereo_hoi_pipeline/):
    python scripts/summarize_results.py gs://op-apna/processed/trimmed/run2/
    python scripts/summarize_results.py gs://op-apna/processed/trimmed/run2/ --no-upload
"""

import argparse
import csv
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from video_pipeline.core.gcp_auth import CREDENTIAL_MODES, get_credentials  # noqa: E402
from video_pipeline.ego_cli import SUMMARY_FIELDS, folder_prefix  # noqa: E402
from video_pipeline.ingestion.gcs import GcsStorage  # noqa: E402
from video_pipeline.reporting.reference_sheet import detail_csv, sheet_csv  # noqa: E402


def batch_row(report: dict, result_folder: str) -> dict:
    """The row a batch writes for this recording (see orchestration/ego_session.run_session)."""
    return {"session": (report.get("session") or {}).get("url", result_folder), "status": report.get("verdict"),
            "reasons": "; ".join(r["message"] for r in report.get("fail_reasons") or []),
            "source_seconds": (report.get("technical") or {}).get("duration_s"),
            "kept_seconds": (report.get("cropping") or {}).get("kept_seconds", 0),
            "clips": len(report.get("clips") or []),
            "calibration": (report.get("calibration") or {}).get("result"),
            "elapsed_s": "", "result_folder": result_folder, "report": report}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("folder", help="gs://bucket/path/ holding the result folders")
    p.add_argument("--credentials", choices=sorted(CREDENTIAL_MODES), default="gcloud",
                   help="as gcp.credentials (default gcloud: the account `gcloud` is logged in with)")
    p.add_argument("--project", default="datadensity")
    p.add_argument("--no-upload", action="store_true", help="only write the files locally")
    args = p.parse_args()

    bucket, prefix = folder_prefix(args.folder, "folder")
    credentials, _ = get_credentials(args.credentials)
    storage = GcsStorage(credentials, args.project)
    reports = sorted(o.name for o in storage.list_objects(bucket, prefix)
                     if o.name.endswith("/qa_report.json") and "/runs/" not in o.name[len(prefix):])
    if not reports:
        print(f"No qa_report.json below gs://{bucket}/{prefix}", file=sys.stderr)
        return 1
    rows = [batch_row(json.loads(storage.read_text(bucket, name)), f"gs://{bucket}/{name[:-len('qa_report.json')]}")
            for name in reports]
    rows.sort(key=lambda r: ((r["report"].get("session") or {}).get("format") or "", r["session"]))

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=[*SUMMARY_FIELDS, "result_folder"], extrasaction="ignore",
                            lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    files = {"summary.csv": buffer.getvalue(), "sheet.csv": sheet_csv(rows), "detail.csv": detail_csv(rows)}

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    local = Path("outputs") / "summaries" / stamp
    local.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (local / name).write_text(text, encoding="utf-8")
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"{len(rows)} recordings: {counts}. Files: {local.resolve()}")
    if args.no_upload:
        return 0
    target = f"{prefix}_summary/"
    if storage.list_objects(bucket, target):
        target = f"{prefix}_summary_{stamp}/"
    for name in files:
        storage.upload(local / name, bucket, target + name, overwrite=False, content_type="text/csv")
    print(f"Uploaded: gs://{bucket}/{target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
