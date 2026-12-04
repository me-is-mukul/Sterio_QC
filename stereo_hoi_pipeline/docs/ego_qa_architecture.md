# Egocentric QA Pipeline — Process Flow & Output Structure

Visual reference for the **Tier 2 Local ($0)** egocentric QA batch pipeline (`scripts/run_gcs_batch.py`, default config [`configs/ego_qa.yaml`](../configs/ego_qa.yaml)).

> A standalone browser-viewable HTML diagram is also available at [`ego_qa_architecture.html`](ego_qa_architecture.html).

---

## 1. Process Flow (Tier 2 Local, $0)

```mermaid
flowchart TD
    IN["IN: GCS Source Discovery & Format Auto-Detection<br/>Streamed via 16 MB ranged reads · 0 raw video on disk<br/>Formats: mcap · robocap (#segN) · hydra (flat + chunks/000..NNN) · egocam_live · egocam_egoc"]

    S1["01 · extract [Gate 1]<br/>Verify required files & gap-free segments<br/>Build cam0.npy, cam1.npy, SI imu_t.npy / imu.npy<br/>EGO-CAM incomplete frame_map fallback capped at ≤ 6% unmapped"]
    F1["FAIL Fast<br/>Missing file, gapped segment,<br/>or > 6% unmapped"]

    S2["02 · technical [Gate 2 · 15 Checks]<br/>Video: 30 ± 1.5 fps, missing ≤ 6%, non-monotonic ≤ 5, eye offset ≤ 10 ms, len ≥ 30 s<br/>IMU (MCAP/RoboCap/Hydra): clock ≤ 5 s, cov ≤ 1.0 s, max gap ≤ 1.0 s, rate ±15% / 10 s<br/>Decode: 100% FFmpeg decode (0 errs), black/freeze ≥ 10 s (fail if ≥ 50%), 2 s JPEGs + 24 PNG pairs"]
    F2["FAIL Fast<br/>Write report + logs only<br/>(no clips)"]

    S3["03 · calibration [Informational · Never Fails]<br/>RANSAC 3 px across 24 stereo PNG pairs<br/>Rectified if median vert ≤ 1.5 px & p95 ≤ 5.0 px (≥ 200 inliers, ≥ 10 pairs)<br/>Verify left/right eye order (eyes_swapped flag)"]

    S4["04 · labelling [$0 Local · No API · Every 2 s]<br/>MediaPipe Hand Landmarker (both eyes, conf 0.2, wearer-only min_size 0.08, max_down 0.5)<br/>Motion + Gyro Idle (160 px diff ≤ 0.20 AND ±1 s median gyro ≤ 0.25 rad/s)"]

    S5["05 / 07 · content_recording & content_clips [OFF in Tier 2]<br/>content.enabled: false by default<br/>Optional VLM via configs/ego_qa_gemini.yaml or ego_qa_with_vlm.yaml"]

    S6["06 · cropping [Gate 3 · ≥ 30 s Left]<br/>Cut consecutive flagged runs ≥ 10 s (idle + motion-gated no_hands + defects)<br/>no_hands gate: gyro ≤ 0.35 rad/s (IMU rigs) or delta_px ≤ 0.50 (EGO-CAM)<br/>Split at missing-frame gaps > 0.5 s → shrink to common keyframes → drop pieces < 30 s"]
    F6["FAIL (nothing_left)<br/>Zero pieces ≥ 30 s<br/>survive cutting"]

    S8["08 · clips [PASS · Lossless Stream-Copy Export]<br/>Re-stream kept HEVC/MJPEG packets (no re-encode) → left.mp4 + right.mp4 or stereo_sbs.mp4<br/>Verify each clip via ffprobe, slice exact frame_times.csv & imu.csv<br/>Upload qa_report.json LAST (atomic completion marker) & clean local work files"]

    IN --> S1
    S1 -- "Integrity failed" --> F1
    S1 -- "Unified tables ready" --> S2
    S2 -- "Technical check failed" --> F2
    S2 -- "24 stereo PNGs + 0.5 fps JPEGs" --> S3
    S3 --> S4
    S4 --> S5
    S5 --> S6
    S6 -- "0 kept pieces ≥ 30 s" --> F6
    S6 -- "Kept keyframe ranges → PASS" --> S8
```

### Stage Summary

| Step | Type | Purpose |
|---|---|---|
| `extract` | Hard Gate 1 | Lists GCS objects at pinned generations, detects format, verifies required files & contiguous segment numbers, builds per-segment frame & SI IMU index tables. |
| `technical` | Hard Gate 2 (15 checks) | Checks FPS (`30 ± 1.5`), missing frames (`≤ 6%`), non-monotonic timestamps (`≤ 5`), stereo eye offset (`≤ 10 ms`, `≤ 5` edge frames trimmed), minimum length (`≥ 30 s`), IMU clock/coverage/gap (`≤ 1.0 s`)/rate (`±15%`), 100% FFmpeg decode (`0` errors), and `blackdetect`/`freezedetect` (`≥ 10 s`, fail if `≥ 50%`). |
| `calibration` | Informational | Classifies stereo pairs as `rectified` vs `unrectified` and checks true left/right eye order (`eyes_swapped`). Never fails a recording. |
| `labelling` | `$0` Local Model | Runs every `2 s` (`0.5 fps`): MediaPipe Hand Landmarker on both eyes with strict wearer-only filtering + model-free pixel-diff & gyro idle classifier. |
| `content_recording` / `content_clips` | Optional VLM (OFF) | Disabled in Tier 2 (`content.enabled: false`). Enable with `--config configs/ego_qa_gemini.yaml` or `ego_qa_with_vlm.yaml`. |
| `cropping` | Hard Gate 3 | Cuts flagged runs `≥ 10 s` (`idle`, motion-gated `no_hands`, black/frozen defects), splits at missing-frame gaps `> 0.5 s`, snaps inward to common stereo keyframes, drops pieces `< 30 s`. Fails (`nothing_left`) if zero pieces survive. |
| `clips` | Export (PASS) | Stream-copies kept raw packets from GCS without re-encoding, verifies each MP4 with `ffprobe`, slices exact `frame_times.csv` and `imu.csv`, uploads `qa_report.json` last, and cleans up local files. |

---

## 2. Output Structure

Written to `<dest>` in GCS, or locally under `work.directory` (`outputs/ego_qa/`) when `--no-upload` is set.

### Per-Recording Result Folder

```text
<dest>/<path_below_source>/            # robocap: .../<session>/seg<N>/
├── qa_report.json                     # Verdict, fail reasons, 15 checks, cuts, clips (uploaded LAST)
├── labels.csv                         # Per-2 s hands, bystander count, motion/gyro, luma, sharpness
├── calibration.json                   # Rectified/unrectified, epipolar px error, eye order
├── source_listing.json                # Detected format + exact GCS object generations & hashes
├── clips/                             # Present on PASS only (omitted on FAIL)
│   └── clip_000/ … clip_NNN/          # One folder per kept >= 30 s piece
│       ├── left.mp4 + right.mp4       # Pair rigs (MCAP, RoboCap), lossless stream copy
│       ├── stereo_sbs.mp4             # SBS rigs (Hydra, EGO-CAM), lossless stream copy
│       ├── frame_times.csv            # Exact ns capture timestamp per frame
│       ├── imu.csv                    # Time-synced SI gyro/accel (empty on EGO-CAM)
│       └── clip.json                  # Bounds, eye crops, calibration, ffprobe verification
├── recording/                         # Copies of source metadata (session/meta/calibration.json)
├── labels/                            # Cached raw per-model JSONL & decisions
└── logs/                              # processing.log, manifest.json, resolved_config.yaml
```

### Batch Summary Folder

```text
<dest>/_batches/<batch_id>/            # Also written locally under outputs/ego_qa/_batches/
├── summary.csv                        # 1 row/recording: status, reasons, source_s, kept_s, clips, elapsed_s
├── sheet.csv                          # Reference QA format: Date, Headset, Rig, Status, hrs breakdown, Rejection group
├── detail.csv                         # 1 row per removed stretch: start/end/length (s), main reason, % shares
└── sessions.txt                       # Exact list of recording URLs processed in this batch
```

### Status, Re-Run & Safety Semantics

| Status | Meaning |
|---|---|
| **PASS** | Technical checks OK and `≥ 1` kept clip `≥ 30 s` exported. |
| **FAIL** | QA rejection — `qa_report.json` + logs written, `0` clips created. |
| **ERROR** | Infrastructure/model failure (exit code `1`) — re-running the same command resumes cleanly. |
| **SKIPPED** | `qa_report.json` already exists in `--dest` (use `--force` to redo). |

- **Atomic Upload Safety:** `qa_report.json` is always uploaded last so interrupted runs never appear complete and resume automatically.
- **Zero Raw Video Storage:** Only index tables, 2 s JPEGs, and one clip MP4 at a time touch local disk; local files are removed after upload.
- **Read-Only Source Bucket:** `--source` is never modified.

---

## Source & Config References

- Batch CLI & discovery: [`ego_cli.py`](../src/video_pipeline/ego_cli.py) · [`detect.py`](../src/video_pipeline/ingestion/formats/detect.py)
- Per-session orchestrator: [`ego_session.py`](../src/video_pipeline/orchestration/ego_session.py)
- Tier 2 defaults: [`ego_qa.yaml`](../configs/ego_qa.yaml) · Full spec: [`ego_qa.md`](ego_qa.md)
