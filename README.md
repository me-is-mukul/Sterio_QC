# Stereo QC: egocentric video quality tools

Quality checks for egocentric (first-person, head-worn) stereo video: which recordings pass, which
stretches are cut, and the clean clips that are kept.

## Contents

1. [What is in this repository](#what-is-in-this-repository)
2. [Setup](#setup)
3. [Egocentric QA batch (Cloud Storage)](#egocentric-qa-batch-cloud-storage)
   1. [Supported recording formats](#supported-recording-formats)
   2. [How to arrange a source folder](#how-to-arrange-a-source-folder)
   3. [Run it](#run-it)
   4. [What you get](#what-you-get)
   5. [Tweaking the parameters](#tweaking-the-parameters)
   6. [Command-line options](#command-line-options)
4. [Stereo HOI pipeline (local MP4)](#stereo-hoi-pipeline-local-mp4)
5. [Hand and technical QC (clip lists)](#hand-and-technical-qc-clip-lists)
6. [Where every setting lives](#where-every-setting-lives)
7. [Documentation](#documentation)

---

## What is in this repository

| Module | Input | What it does |
|---|---|---|
| [`stereo_hoi_pipeline/`](stereo_hoi_pipeline/), **egocentric QA batch** (`scripts/run_gcs_batch.py`) | Recording folders in Google Cloud Storage | The QA pass/fail sheet for every recording: technical checks, stereo calibration, cutting idle / no-hands stretches, and writing the kept clips (both eyes + IMU). |
| [`stereo_hoi_pipeline/`](stereo_hoi_pipeline/), **HOI pipeline** (`scripts/run_pipeline.py`) | One side-by-side stereo MP4 on disk | Cuts the stretches without hand-object interaction and gives metrics, QC checks and a web dashboard. |
| [`hand_qc/`](hand_qc/) | A CSV list of clip links | A PASS/FAIL checklist per clip: hand presence, interaction, tracking, landmarks, bitrate, sharpness, blockiness and more. |

```text
stereo_hoi_pipeline/                     hand_qc/
├── configs/   settings (YAML)           ├── config/hand_qc.yaml  settings
├── scripts/   entry points              ├── clip_lists/          input clip lists (CSV)
├── src/  docs/  tests/  models/         ├── videos/              downloaded videos (automatic)
├── videos/    local input videos        ├── outputs/<list>/      results
└── outputs/   results / work folder     └── README.md
```

## Setup

Requires Python 3.11–3.13 and FFmpeg ≥ 6.0 (`ffmpeg` and `ffprobe` on PATH).

```bash
python -m venv venv
# Windows: venv\Scripts\activate    macOS/Linux: source venv/bin/activate
pip install -r stereo_hoi_pipeline/requirements.txt -r hand_qc/requirements.txt
```

On a Linux VM, MediaPipe also needs `sudo apt-get install -y libegl1 libgles2`. The VM setup
is described in [docs/ego_qa.md, VM setup](stereo_hoi_pipeline/docs/ego_qa.md#vm-setup-once-per-vm).

---

## Egocentric QA batch (Cloud Storage)

`stereo_hoi_pipeline/scripts/run_gcs_batch.py` reads recordings straight from a bucket. It streams
them and never saves raw video to disk. It judges each recording and writes the results and the
kept clips to a destination folder. By default no AI service is used: MediaPipe finds the hands and
a motion check finds idle time. A Gemini setup is optional and billed (see
[Tweaking the parameters](#tweaking-the-parameters)).

### Supported recording formats

A recording's format is detected from the **names of the files directly inside its folder**.
Nothing has to be configured.

| Format (rig name in `sheet.csv`) | Recognised by | Must be present (missing = FAIL) | Used | One recording = |
|---|---|---|---|---|
| **robocap** (RoboCap) | `robocap_segment<N>_<file>` | segments numbered from **1** with no gaps; in each segment `video_left_front.mp4`, `video_right_front.mp4` and `imu_left.db` | the two front cameras (HEVC MP4) as left/right eye; IMU from `imu_left.db` | **one segment** (`<folder>/#seg<N>`) |
| **mcap** (MCAP) | `ego_<NNNN>.mcap` | `session.json` and `ego_0000.mcap`, …, numbered from **0** with no gaps | topics `/ego/camera/0`, `/ego/camera/1` (H.265) and `/ego/imu/0/raw` | the whole folder |
| **hydra** (OpenRobot) | `video.h265`, `frames.idx`, `h265_frame_meta.csv`, `stereo_calibration.bin`, or `chunks/000/` | `video.h265`, `frames.idx`, `h265_frame_meta.csv` (flat, or contiguous `chunks/000..NNN/` subfolders) | one side-by-side HEVC picture (left half / right half); IMU from `h265_imu.csv`; width from `meta.json` (or `default_width`) | the whole folder |
| **egocam_live** (Eye 2 (live)) | `video_live_<NNNN>.mp4` or `frame_map.csv` | `frame_map.csv` and `video_live_0000.mp4`, …, numbered from **0** with no gaps | side-by-side HEVC MP4s, eye crop from `calibration.json`; frame times and lost frames from `frame_map.csv` | the whole folder |
| **egocam_egoc** (Eye 2) | `capture.egoc` (or only `calibration.json`) | `capture.egoc` | side-by-side MJPEG container, eye crop from `calibration.json` | the whole folder |

Notes:

* **Robocap**: the other robocap files (`video_left.mp4`, `video_*_eye.mp4`, `imu_right.db`,
  `mag_middle.db`) are listed but not used. To use another camera pair, set
  `formats.robocap.cameras`.
* **EGO-CAM** (both kinds): the IMU sits inside a barcode in the video and is not decoded yet, so
  their IMU checks are reported as "not checked".
* **Every format**: a recording shorter than **30 s** is rejected ("Shorter than 30 s").
* **More detail**: what each reader relies on is in
  [docs/ego_qa.md, Recording formats](stereo_hoi_pipeline/docs/ego_qa.md#recording-formats).

### How to arrange a source folder

The rules the batch follows when it lists a `--source` folder:

1. **One recording session = one folder.** A folder is a session when the files *directly inside
   it* match one format above. Put each session in its own folder.
2. **Do not mix formats or sessions in one folder.** If one folder holds files of two formats, only
   one format is used, in this order: mcap → robocap → hydra → egocam_live → egocam_egoc. The other
   files are ignored. Two robocap sessions in one folder would merge into one.
3. **Any depth above the session folders is fine.** For example `<date>/<headset>/<id>/<session>/`.
   Every sub-folder is looked at on its own, and nested folders are separate sessions.
4. **Name segment files exactly as the device writes them**, with numbers that have no gaps:
   * robocap: `robocap_segment1_…`, `robocap_segment2_…`, … (from 1; `segment10` sorts after
     `segment9`, by number);
   * MCAP: `ego_0000.mcap`, `ego_0001.mcap`, … (from 0);
   * EGO-CAM live: `video_live_0000.mp4`, … (from 0).
5. **What is skipped**:
   * folders whose files match no format (macOS `.fseventsd`, empty folders, notes) are counted
     as "not a recording";
   * unknown extra files inside a session folder are ignored;
   * robocap files ending in `.part` or `.tmp` are ignored.
6. **`--source` can be any level**: a whole day, one headset, or a single session folder.

```text
gs://op-datoric/raw/Op_DD/10-11-2026/          <- --source (any level works)
└── SDC618/                                    <- headset folder (sheet column "Headset" = SDCnnn)
    └── e9316068b04e4b77/                      <- any number of extra folder levels
        ├── 20210116_000922_session1/          <- session 1: robocap, 1 segment
        │   ├── robocap_segment1_video_left_front.mp4
        │   ├── robocap_segment1_video_right_front.mp4
        │   ├── robocap_segment1_imu_left.db
        │   └── robocap_segment1_… (other cameras, imu_right.db, mag_middle.db)
        └── 20210116_003352_session3/          <- session 3: robocap, 11 segments = 11 recordings
            ├── robocap_segment1_…  …  robocap_segment11_…
```

How the results are named, as in the reference sheet:
* the folder just above the `SDC…` headset folder is the "Upload date folder";
* a robocap segment is reported as `<session folder>#seg<N>`.

### Run it

From `stereo_hoi_pipeline/`:

```bash
# 1. See the numbered list of SESSION FOLDERS (and what --start/--end would pick). Processes nothing.
python scripts/run_gcs_batch.py --list-sessions gs://op-datoric/raw/Op_DD/10-11-2026/ --start 1 --end 5

# 2. Process session folders 1..5 (every segment of each); results go below --dest
python scripts/run_gcs_batch.py --source gs://op-datoric/raw/Op_DD/10-11-2026/ \
    --dest gs://op-datoric/processed/Op_DD/10-11-2026/ --start 1 --end 5
```

How the selection and re-runs work:
* `--start`/`--end` count **session folders**. A robocap folder with 20 segments is one number, and
  its 20 segments are then judged one by one.
* A session that already has a result in `--dest` is skipped, so running the same command again
  continues where it stopped. Add `--force` to redo sessions that already have a result.
* Run long batches inside `tmux` on the VM.

### What you get

Per recording, in `<dest>/<path below source>/` (robocap: `…/<session>/seg<N>/`):

| File | Content |
|---|---|
| `qa_report.json` | verdict PASS / FAIL, every check with its numbers, the cuts and the removed stretches |
| `clips/clip_NNN/` | the kept pieces: `left.mp4` + `right.mp4` (or `stereo_sbs.mp4`), copied without re-encoding; `imu.csv` (only the clip's time range); `frame_times.csv`; `clip.json` |
| `labels.csv` | one row per 2 s sample: hands, idle, the decision, brightness, sharpness, head motion |
| `calibration.json` | rectified / unrectified, vertical offsets, eye order |
| `logs/` | `processing.log`, `manifest.json`, the configuration that was used |

Per batch, in `<dest>/_batches/<batch id>/` (also kept locally in `outputs/ego_qa/_batches/`):

| File | Content |
|---|---|
| `summary.csv` | one row per recording: status, reasons, source and kept seconds, clips |
| `sheet.csv` | **reference format**, one row per recording: Status (Accepted / Accepted (partly cut) / Rejected), source / accepted / cut / no-video hours, Reason, Rejection group |
| `detail.csv` | **reference format**, one row per removed stretch: start, end, length, main reason, share of samples per reason |

### Tweaking the parameters

All settings are in **[`stereo_hoi_pipeline/configs/ego_qa.yaml`](stereo_hoi_pipeline/configs/ego_qa.yaml)**.
Every key has a comment there.

**Three ways to change a setting** (a later one wins over an earlier one):

1. Edit `configs/ego_qa.yaml`. This changes the default for every run.
2. Write your own small YAML with only the keys you change, and pass it with
   `--config my_settings.yaml`. Only keys that exist in `ego_qa.yaml` are accepted, so a typo
   stops the run instead of being ignored.
3. Use command-line options: `--source`, `--dest`, `--content-screen on|off` and the others in
   [Command-line options](#command-line-options).

Example `my_settings.yaml`:

```yaml
cropping:
  cut_seconds: 20              # cut only stretches of 20 s or more
technical:
  max_missing_frame_share: 0.03
```

**The keys you are most likely to change:**

| What you want | Key in `configs/ego_qa.yaml` | Default |
|---|---|---|
| Shortest stretch that is cut (idle / no hands / content reasons) | `cropping.cut_seconds` | `10` |
| Shortest kept piece (shorter pieces between cuts are dropped) | `cropping.min_piece_seconds` | `30` |
| Shortest recording that can pass | `technical.min_recording_seconds` | `30` |
| Also cut black / frozen stretches | `cropping.cut_defects` | `true` |
| How many models must agree before a cut | `cropping.min_models_per_decision` | `1` |
| Gate MediaPipe `no_hands` cuts on low/moderate motion | `cropping.require_idle_for_no_hands`, `no_hands_max_gyro_rad_s`, `no_hands_max_changed_fraction` | `true`, `0.35`, `0.50` |
| Time between labelled frames | `labelling.interval_seconds` | `2` |
| Frame rate and tolerance | `technical.expected_fps`, `technical.fps_tolerance` | `30`, `1.5` |
| Lost frames allowed before FAIL (also caps EGO-CAM unmapped frames) | `technical.max_missing_frame_share` | `0.06` (6 %) |
| Gap that splits the kept footage | `technical.max_frame_gap_seconds` | `0.5` |
| Left/right eye time offset allowed | `technical.max_eye_offset_ms` | `10` |
| Unpaired edge frames trimmed per end / non-monotonic timestamps tolerated | `technical.max_unpaired_edge_frames`, `technical.max_non_monotonic_frames` | `5`, `5` |
| Black / frozen detection; share of the recording that fails it | `technical.black_*`, `technical.freeze_*`, `technical.max_defect_fraction` | 10 s, 10 s, `0.5` |
| IMU checks (max gap, coverage margin, rate tolerance) | `technical.imu_max_gap_seconds`, `imu_coverage_tolerance_seconds`, `imu_rate_tolerance` | `1.0 s`, `1.0 s`, `0.15` (±15 %) |
| EGO-CAM live incomplete `frame_map.csv` fallback (capped at `max_missing_frame_share`) | `formats.egocam.allow_incomplete_frame_map` | `true` |
| Rectified / unrectified limits | `calibration.max_median_vertical_px`, `calibration.max_p95_vertical_px` | `1.5`, `5.0` |
| Hand detector sensitivity & strict wearer-only filter | `mediapipe.min_hand_detection_confidence`, `min_hand_presence_confidence`, `min_hand_size`, `max_pointing_down`, `both_eyes` | `0.2`, `0.2`, `0.08`, `0.5`, `true` |
| Idle detector sensitivity | `motion.max_changed_fraction`, `motion.max_gyro_rad_s` | `0.20`, `0.25` |
| Content screen (minors, phone, private moments, lens, headset not worn) | `content.enabled`, `content.cut_as_stretches` | `false`, all five cut as stretches |
| Which robocap cameras are the eyes | `formats.robocap.cameras` | `[video_left_front.mp4, video_right_front.mp4]` |
| MCAP segment file names | `source.segment_pattern` | `^ego_(\d+)\.mcap$` |
| What happens to a session that already has a result | `upload.on_existing` | `skip` (or `overwrite`, `new_run_folder`) |
| Local work folder; delete local files after upload | `work.directory`, `work.delete_local_files_after_upload` | `outputs/ego_qa`, `true` |
| Which models label the frames | `models` | MediaPipe + motion (no AI service) |

**Ready-made alternative configs** (pass them with `--config`):

| File | What it switches on |
|---|---|
| [`configs/ego_qa_gemini.yaml`](stereo_hoi_pipeline/configs/ego_qa_gemini.yaml) | Gemini labels every 2 s frame with the reference QA's definitions (idle = no work in hand, phone use, minors, …). Closest to the reference results. **Billed**: one call per 2 s of video. |
| [`configs/ego_qa_with_vlm.yaml`](stereo_hoi_pipeline/configs/ego_qa_with_vlm.yaml) | The QA sheet's two-model setup: the model endpoint in `.env` plus Gemini; both must agree before anything is cut. **Billed.** |

### Command-line options

| Option | Meaning |
|---|---|
| `--source GS_URL` | Folder to read recordings from (any level, see [How to arrange a source folder](#how-to-arrange-a-source-folder)). |
| `--dest GS_URL` | Folder to write results to. Each result goes to `<dest>/<path below the source>/`. |
| `--list-sessions [GS_URL]` | Print the numbered list of session folders and the sizes, then exit. |
| `--start N` / `--end N` | Process session folders N…M of that list (both included). |
| `--session GS_URL` | Process only this session folder (repeatable). `<folder>/#seg2` = only robocap segment 2. |
| `--sessions-file FILE` | Process the session URLs listed in a file (one per line, `#` comments allowed). |
| `--config FILE` | Your settings file (see [Tweaking the parameters](#tweaking-the-parameters)). |
| `--content-screen on\|off` | Switch the content screen on or off for this run. Needs a content model. |
| `--force` | Redo sessions that already have a result. |
| `--no-upload` | Keep results locally (`outputs/ego_qa/`) and write nothing to the bucket. |
| `--max-segments N` | Test only: use the first N segments of each session. |
| `--until STEP` | Test only: stop after a step (`extract`, `technical`, `calibration`, `labelling`, `cropping`, …). |
| `--log-level LEVEL` | `DEBUG`, `INFO`, `WARNING` or `ERROR`. |

Every option is also listed by `python scripts/run_gcs_batch.py --help`. Every check and step is
explained in [docs/ego_qa.md](stereo_hoi_pipeline/docs/ego_qa.md).

---

## Stereo HOI pipeline (local MP4)

**Input:** one **side-by-side stereo MP4** (left eye = left half, right eye = right half) in
`stereo_hoi_pipeline/videos/`, or any path on disk.

```bash
cd stereo_hoi_pipeline
python scripts/run_pipeline.py --input <video file> --waste-threshold 5
python scripts/serve_ui.py                      # dashboard: http://localhost:8000
```

* **Results:** written to `stereo_hoi_pipeline/outputs/<video name>/`.
* **Useful options:** `--sample-fps <pairs per second>`, `--verify-with vlm`, `--resume`.
* **Settings:** see [Where every setting lives](#where-every-setting-lives).
* **Details:** [stereo_hoi_pipeline/README.md](stereo_hoi_pipeline/README.md).

## Hand and technical QC (clip lists)

**Input:** a CSV list of clip links. Template:
[`hand_qc/clip_lists/example_clip_list.csv`](hand_qc/clip_lists/example_clip_list.csv).

```bash
cd hand_qc
python run_hand_qc.py --csv <file path> --workers 4
```

Results are written to `hand_qc/outputs/<csv file name>/`: `qc_checklist.xlsx` and `qc_report.html`.

```csv
Dataset,Category,Task,Camera,URL_or_File,Notes
Mono,<category>,<task>,,https://storage.googleapis.com/<bucket>/<path>.mp4,
Stereo,<category>,<task>,<camera>,gs://<bucket>/<path>.mp4,
Six-Cam,<category>,,<camera>,gs://<bucket>/<path>.mp4,<notes>
```

| Column | Required | Content |
|---|---|---|
| `Dataset` | yes | `Mono` (single view), `Stereo` (left/right side by side) or `Six-Cam` (3×2 grid) |
| `URL_or_File` | yes | Google Cloud Storage link (`https://storage.googleapis.com/...` or `gs://...`). Rows without a usable link are reported as `SOURCE MISSING`. |
| `Category`, `Task`, `Camera`, `Notes` | column required, value optional | Free text, copied into the checklist |

---

## Where every setting lives

| Module | File | What it controls |
|---|---|---|
| Egocentric QA batch | [`stereo_hoi_pipeline/configs/ego_qa.yaml`](stereo_hoi_pipeline/configs/ego_qa.yaml) | everything in [Tweaking the parameters](#tweaking-the-parameters) |
| Egocentric QA batch | [`stereo_hoi_pipeline/configs/ego_qa_gemini.yaml`](stereo_hoi_pipeline/configs/ego_qa_gemini.yaml), [`ego_qa_with_vlm.yaml`](stereo_hoi_pipeline/configs/ego_qa_with_vlm.yaml) | optional AI-model setups (billed) |
| Egocentric QA batch | `stereo_hoi_pipeline/.env` | model endpoint addresses and keys (copy `.env.example`; never committed) |
| HOI pipeline | [`stereo_hoi_pipeline/configs/processing.yaml`](stereo_hoi_pipeline/configs/processing.yaml) | stereo layout, sampling rate, waste threshold, verification, QC checks |
| HOI pipeline | [`stereo_hoi_pipeline/configs/inference.yaml`](stereo_hoi_pipeline/configs/inference.yaml) | hand detection and model settings |
| HOI pipeline | [`stereo_hoi_pipeline/configs/default.yaml`](stereo_hoi_pipeline/configs/default.yaml) | folders, tools, logging, dashboard |
| HOI pipeline | [`stereo_hoi_pipeline/configs/nvenc.yaml`](stereo_hoi_pipeline/configs/nvenc.yaml) | encode on an NVIDIA GPU (`--config configs/nvenc.yaml`) |
| Hand and technical QC | [`hand_qc/config/hand_qc.yaml`](hand_qc/config/hand_qc.yaml) | download, workers, frame-quality limits, wearer / grasp rules, PASS thresholds |

## Documentation

| Egocentric QA batch | Stereo HOI pipeline | Hand and technical QC |
|---|---|---|
| [All checks, formats, results, models](stereo_hoi_pipeline/docs/ego_qa.md) | [Overview and usage](stereo_hoi_pipeline/README.md) | [Usage and PASS rules](hand_qc/README.md) |
| [Process flow & output diagram](stereo_hoi_pipeline/docs/ego_qa_architecture.md) ([HTML](stereo_hoi_pipeline/docs/ego_qa_architecture.html)) | [Setup, model option, Docker, troubleshooting](stereo_hoi_pipeline/docs/guide.md) | [Methodology and limitations](hand_qc/docs/METHODOLOGY.md) |
| [Decisions with the client](talking_to_mukul.md) | [Review playbook](stereo_hoi_pipeline/docs/qc_playbook.md) · [Stages and CLI](stereo_hoi_pipeline/docs/pipeline.md) | [Output file formats](hand_qc/docs/DATA_FORMAT.md) |
| | [Detectors](stereo_hoi_pipeline/docs/inference.md) · [Dashboard](stereo_hoi_pipeline/docs/dashboard.md) · [Data schema](stereo_hoi_pipeline/docs/data_schema.md) | |
| | [Architecture](stereo_hoi_pipeline/docs/architecture.md) · [Reproducibility](stereo_hoi_pipeline/docs/reproducibility.md) · [Decisions](stereo_hoi_pipeline/docs/decisions.md) | |

Not in the repository (see `.gitignore`): `.env`, virtual environments, videos, clip lists with
private links, and all generated output.
