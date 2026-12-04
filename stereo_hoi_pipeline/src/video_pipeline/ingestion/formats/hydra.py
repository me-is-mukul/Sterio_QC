"""Hydra sessions (S_YYYYMMDD_HHMMSS/): one side-by-side HEVC elementary stream for both eyes.

Two layouts are supported:
  * Flat: video.h265, frames.idx, h265_frame_meta.csv, h265_imu.csv directly in the session folder.
    The single video file can be 100 GB, so it is indexed in virtual chunks of `chunk_frames` frames.
  * Chunked: per-chunk subfolders chunks/000/, chunks/001/, ... each holding its own ~30 s
    video.h265, chunk-local frames.idx, h265_frame_meta.csv, h265_imu.csv, and chunk.json.
    Each chunk is indexed as one resumable segment and stitched into a single recording.

  video.h265            Annex-B HEVC, 3840x1200 (left eye x 0-1920, right eye x 1920-3840)
  frames.idx            CSV: frame, host_ns, pts_raw, offset, len  (byte range of every frame)
  h265_frame_meta.csv   per frame and eye: frame_pts_us = sensor capture time (us)
  h265_imu.csv          gyro (deg/s) and accel (g) samples, pts_us on the same sensor clock
  meta.json, session.json, stereo_calibration.bin (binary, format unknown: not used)
"""

from __future__ import annotations

import csv
import io
import logging
import math
import time
from array import array
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from video_pipeline.core.errors import IngestionError
from video_pipeline.ingestion.formats.base import (
    RecordingReader,
    contiguous_checks,
    empty_table,
    file_checks,
    frame_table,
    imu_rows,
    interpolate_onto,
    load_summary,
    write_segment,
)
from video_pipeline.ingestion.mcap_reader import IMU_COLUMNS, frame_flags, segment_dir

logger = logging.getLogger("video_pipeline.ego")
G = 9.80665


class HydraReader(RecordingReader):
    format = "hydra"
    layout = "sbs"
    codec = "hevc"
    description = "Hydra (side-by-side video.h265 + frames.idx + CSV sensor files)"
    metadata_files = ("session.json", "meta.json")

    def fingerprint_extra(self) -> Any:
        return {"hydra": self.cfg.get("formats.hydra")}

    def _is_chunked(self) -> bool:
        prefix = self.listing.session.prefix
        return any(o.name[len(prefix):].startswith("chunks/")
                   for s in self.listing.segments for o in s.files.values())

    def required_files(self) -> list[dict[str, Any]]:
        if self._is_chunked():
            return contiguous_checks([s.number for s in self.listing.segments], 0, "chunks/000/video.h265")
        video = bool(self.listing.segments)
        return [{"check": "file_present:video.h265", "passed": video,
                 "message": "video.h265 present" if video else "video.h265 missing"}] + \
            file_checks(self.listing.files, ["frames.idx", "h265_frame_meta.csv"])

    # --- CSV index parsing (shared between flat and chunked layouts) -------------------------------
    def _open_csv(self, obj):
        raw = self.open(obj)
        return raw, csv.reader(io.TextIOWrapper(raw, encoding="utf-8", newline=""))

    def _parse_csv_index(self, frames_obj, meta_obj, imu_obj) -> dict[str, np.ndarray]:
        raw, reader = self._open_csv(frames_obj)
        values = array("q")
        with raw:
            header = next(reader, None)
            if header:
                cols = [header.index(c) for c in ("frame", "pts_raw", "offset", "len")]
                for r in reader:
                    if r:
                        values.extend(int(r[c]) for c in cols)
        idx = np.frombuffer(values, dtype=np.int64).reshape(-1, 4).copy()
        order = np.argsort(idx[:, 0], kind="stable")
        idx = idx[order]
        n = len(idx)
        left = np.full(n, -1, dtype=np.int64)
        right = np.full(n, -1, dtype=np.int64)
        frames = idx[:, 0]
        dense = bool(n) and np.array_equal(frames, np.arange(n))      # frame numbers 0..n-1 (the usual case)
        position = None if dense else {int(f): i for i, f in enumerate(frames)}
        if meta_obj is not None and meta_obj.size > 0:
            raw, reader = self._open_csv(meta_obj)
            with raw:
                header = next(reader, None)
                if header:
                    i_f, i_side, i_pts = header.index("video_frame"), header.index("side"), header.index("frame_pts_us")
                    for r in reader:
                        if not r:
                            continue
                        f = int(r[i_f])
                        i = (f if 0 <= f < n else None) if dense else position.get(f)
                        if i is not None:
                            (left if r[i_side] == "left" else right)[i] = int(r[i_pts])
        # typed arrays, not lists of tuples: a long recording has tens of millions of IMU rows
        gyro_t, gyro, acc_t, acc = array("q"), array("d"), array("q"), array("d")
        expected_units = {"gyro": "deg/s", "accel": "g"}
        if imu_obj is not None and imu_obj.size > 0:
            raw, reader = self._open_csv(imu_obj)
            with raw:
                header = next(reader, None)
                if header:
                    i_s, i_t = header.index("sensor"), header.index("pts_us")
                    i_x, i_y, i_z, i_u = (header.index(c) for c in ("x_scaled", "y_scaled", "z_scaled", "units"))
                    for r in reader:
                        if len(r) <= i_u or not r[i_x]:
                            continue
                        sensor = r[i_s]
                        if sensor == "gyro":
                            times, vals = gyro_t, gyro
                        elif sensor == "accel":
                            times, vals = acc_t, acc
                        else:
                            continue
                        if r[i_u] != expected_units[sensor]:
                            raise IngestionError(f"h265_imu.csv: unexpected {sensor} units {r[i_u]!r}")
                        times.append(int(r[i_t]))
                        vals.extend((float(r[i_x]), float(r[i_y]), float(r[i_z])))
        return {"frame": idx[:, 0], "pts_raw": idx[:, 1], "offset": idx[:, 2], "len": idx[:, 3],
                "left_us": left, "right_us": right,
                "gyro_t_us": np.frombuffer(gyro_t, dtype=np.int64).copy(),
                "gyro": np.frombuffer(gyro, dtype=np.float64).reshape(-1, 3).copy(),
                "acc_t_us": np.frombuffer(acc_t, dtype=np.int64).copy(),
                "acc": np.frombuffer(acc, dtype=np.float64).reshape(-1, 3).copy()}

    def _session_index(self) -> dict[str, np.ndarray]:
        cache = self.work_dir / "hydra_index.npz"
        if cache.is_file():
            return dict(np.load(cache))
        t0 = time.perf_counter()
        data = self._parse_csv_index(
            self.listing.files["frames.idx"],
            self.listing.files.get("h265_frame_meta.csv"),
            self.listing.files.get("h265_imu.csv"),
        )
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **data)
        logger.info("Hydra index: %d frames, %d gyro + %d accel samples (parsed in %.1f s)",
                    len(data["frame"]), len(data["gyro_t_us"]), len(data["acc_t_us"]), time.perf_counter() - t0)
        return data

    @staticmethod
    def _eye_times(index: Mapping[str, np.ndarray], key: str) -> tuple[np.ndarray, int]:
        """Sensor capture time (ns) per frame; frames without a frame_meta row get pts_raw + the median
        offset between the two clocks (counted and reported)."""
        us = index[key].copy()
        known = us >= 0
        missing = int((~known).sum())
        if missing and known.any():
            offset = int(np.median(us[known] - index["pts_raw"][known]))
            us[~known] = index["pts_raw"][~known] + offset
        elif missing:
            us = index["pts_raw"].copy()
        return us * 1000, missing

    def _imu(self, index: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        t_us, gyro = index["gyro_t_us"], index["gyro"]
        if len(t_us) == 0:
            return np.zeros(0, dtype=np.int64), np.zeros((0, len(IMU_COLUMNS)), dtype=np.float32)
        order = np.argsort(t_us, kind="stable")
        t_us, gyro = t_us[order], gyro[order]
        keep = np.concatenate([[True], np.diff(t_us) > 0])
        t_us, gyro = t_us[keep], gyro[keep]
        acc = None
        if len(index["acc_t_us"]):
            o = np.argsort(index["acc_t_us"], kind="stable")
            acc = interpolate_onto(t_us.astype(np.float64), index["acc_t_us"][o].astype(np.float64), index["acc"][o]) * G
        return t_us * 1000, imu_rows(gyro * (math.pi / 180.0), acc)

    def extract(self, stream_dir: Path) -> list[int]:
        if not self.listing.segments:
            return []
        if self._is_chunked():
            return self._extract_chunked(stream_dir)
        return self._extract_flat(stream_dir)

    def _extract_flat(self, stream_dir: Path) -> list[int]:
        obj = self.listing.segments[0].files["video"]
        index = self._session_index()
        n = len(index["frame"])
        if n == 0:
            raise IngestionError("frames.idx lists no frames")
        end = int(index["offset"][-1] + index["len"][-1])
        if end > obj.size:
            raise IngestionError(f"frames.idx points beyond the end of video.h265 ({end} > {obj.size} bytes)")
        t0_ns, missing0 = self._eye_times(index, "left_us")
        t1_ns, missing1 = self._eye_times(index, "right_us")
        imu_t, imu = self._imu(index)
        chunk = int(self.cfg.get("formats.hydra.chunk_frames"))
        bounds = list(range(0, n, chunk))
        if self.max_segments is not None:
            bounds = bounds[:self.max_segments]
        identity = [obj.name, obj.generation, n]
        numbers = []
        for number, a in enumerate(bounds):
            b = min(a + chunk, n)
            numbers.append(number)
            summary = load_summary(stream_dir, number)
            if summary is not None and summary.get("objects") == identity:
                continue
            started = time.perf_counter()
            keys, params, bad = self._flags(obj, index["offset"][a:b], index["len"][a:b])
            lo = 0 if number == 0 else int(np.searchsorted(imu_t, t0_ns[a]))
            hi = len(imu_t) if b >= n else int(np.searchsorted(imu_t, t0_ns[b]))
            missing = []
            if bad:
                missing.append(f"{bad} frames of video.h265 do not start with an Annex-B start code")
            if number == 0 and (missing0 or missing1):
                missing.append(f"h265_frame_meta.csv lacks {missing0} left / {missing1} right frame times "
                               "(taken from frames.idx pts_raw)")
            if number == 0 and len(imu_t) == 0:
                missing.append("h265_imu.csv (no IMU samples)")
            sizes = index["len"][a:b]
            summary = write_segment(
                stream_dir, number, f"video.h265 frames {a}-{b - 1}",
                {"cam0": frame_table(t0_ns[a:b], keys, params, number, sizes),
                 "cam1": frame_table(t1_ns[a:b], keys, params, number, sizes)},
                imu_t[lo:hi], imu[lo:hi], missing=missing, extra_arrays={"video_offsets": index["offset"][a:b]},
                info={"objects": identity, "frames": [int(a), int(b)], "width": self._width()})
            logger.info("video.h265 chunk %d/%d: frames %d-%d, %.0f MB, %d keyframes | %.1f s", number + 1, len(bounds),
                        a, b - 1, sizes.sum() / 1e6, int(keys.sum()), time.perf_counter() - started)
        return numbers

    def _extract_chunked(self, stream_dir: Path) -> list[int]:
        segments = self.segments()
        numbers: list[int] = []
        last_imu_t: int | None = None
        for position, seg in enumerate(segments, start=1):
            number = seg.number
            numbers.append(number)
            identity = [[k, o.name, o.generation] for k, o in sorted(seg.files.items())]
            summary = load_summary(stream_dir, number)
            if summary is not None and summary.get("objects") == identity:
                seg_last = (summary.get("imu") or {}).get("last_t_ns")
                if seg_last is not None:
                    last_imu_t = int(seg_last)
                continue
            started = time.perf_counter()
            video_obj = seg.files.get("video")
            frames_obj = seg.files.get("frames.idx")
            meta_obj = seg.files.get("h265_frame_meta.csv")
            imu_obj = seg.files.get("h265_imu.csv")
            chunk_label = f"chunks/{number:03d}/video.h265"
            missing: list[str] = []
            if video_obj is None or video_obj.size == 0:
                missing.append(f"chunks/{number:03d}/video.h265")
            if frames_obj is None or frames_obj.size == 0:
                missing.append(f"chunks/{number:03d}/frames.idx")
            if missing:
                write_segment(
                    stream_dir, number, chunk_label,
                    {"cam0": empty_table(), "cam1": empty_table()},
                    np.zeros(0, dtype=np.int64), np.zeros((0, len(IMU_COLUMNS)), dtype=np.float32),
                    missing=missing, extra_arrays={"video_offsets": np.zeros(0, dtype=np.int64)},
                    info={"objects": identity, "chunk": number, "width": self._width()},
                )
                continue
            index = self._parse_csv_index(frames_obj, meta_obj, imu_obj)
            n = len(index["frame"])
            if n == 0:
                missing.append(f"chunks/{number:03d}/frames.idx (no frames)")
                write_segment(
                    stream_dir, number, chunk_label,
                    {"cam0": empty_table(), "cam1": empty_table()},
                    np.zeros(0, dtype=np.int64), np.zeros((0, len(IMU_COLUMNS)), dtype=np.float32),
                    missing=missing, extra_arrays={"video_offsets": np.zeros(0, dtype=np.int64)},
                    info={"objects": identity, "chunk": number, "width": self._width()},
                )
                continue
            end = int(index["offset"][-1] + index["len"][-1])
            if end > video_obj.size:
                raise IngestionError(f"chunks/{number:03d}/frames.idx points beyond the end of video.h265 "
                                     f"({end} > {video_obj.size} bytes)")
            t0_ns, missing0 = self._eye_times(index, "left_us")
            t1_ns, missing1 = self._eye_times(index, "right_us")
            imu_t, imu = self._imu(index)
            if last_imu_t is not None and len(imu_t):
                keep = imu_t > last_imu_t
                imu_t, imu = imu_t[keep], imu[keep]
            if len(imu_t):
                last_imu_t = int(imu_t[-1])
            keys, params, bad = self._flags(video_obj, index["offset"], index["len"])
            if bad:
                missing.append(f"{bad} frames of {chunk_label} do not start with an Annex-B start code")
            if meta_obj is None or meta_obj.size == 0:
                missing.append(f"chunks/{number:03d}/h265_frame_meta.csv")
            elif missing0 or missing1:
                missing.append(f"chunks/{number:03d}/h265_frame_meta.csv lacks {missing0} left / {missing1} right "
                               "frame times (taken from frames.idx pts_raw)")
            if len(imu_t) == 0 and (imu_obj is None or imu_obj.size == 0):
                missing.append(f"chunks/{number:03d}/h265_imu.csv (no IMU samples)")
            sizes = index["len"]
            write_segment(
                stream_dir, number, chunk_label,
                {"cam0": frame_table(t0_ns, keys, params, number, sizes),
                 "cam1": frame_table(t1_ns, keys, params, number, sizes)},
                imu_t, imu, missing=missing, extra_arrays={"video_offsets": index["offset"]},
                info={"objects": identity, "chunk": number, "width": self._width()},
            )
            if position == 1 or position % 10 == 0 or position == len(segments):
                logger.info("Hydra chunk %d/%d (%s): %d frames, %.0f MB, %d keyframes, %d IMU | %.1f s",
                            position, len(segments), chunk_label, n, sizes.sum() / 1e6, int(keys.sum()), len(imu_t),
                            time.perf_counter() - started)
        return numbers

    def _flags(self, obj, offsets: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        keys = np.zeros(len(offsets), dtype=bool)
        params = np.zeros(len(offsets), dtype=bool)
        bad = 0
        with self.open(obj) as stream:
            position = None
            for i, (off, ln) in enumerate(zip(offsets.tolist(), lengths.tolist())):
                if position != off:
                    stream.seek(off)
                data = stream.read(ln)
                if len(data) != ln:
                    raise IngestionError(f"video.h265: short read at byte {off}")
                position = off + ln
                if not (data.startswith(b"\x00\x00\x01") or data.startswith(b"\x00\x00\x00\x01")):
                    bad += 1
                keys[i], params[i] = frame_flags(data)
        return keys, params, bad

    def _width(self) -> int:
        meta = self.kept_json("meta.json") or {}
        return int((meta.get("video") or {}).get("width") or self.cfg.get("formats.hydra.default_width"))

    def eye_crops(self, stream_dir: Path) -> dict[str, list[int]]:
        width = self._width()
        return {"cam0": [0, width // 2], "cam1": [width // 2, width]}

    def _segment_packets(self, stream_dir: Path, segment: int, rows: Mapping[str, Sequence[tuple[int, int]]]
                         ) -> Iterator[tuple[str, int, bytes]]:
        seg_dir = segment_dir(stream_dir, segment)
        offsets = np.load(seg_dir / "video_offsets.npy")
        if self._is_chunked():
            obj = next(s.files["video"] for s in self.listing.segments if s.number == segment)
        else:
            obj = self.listing.segments[0].files["video"]
        tables = {cam: np.load(seg_dir / f"{cam}.npy") for cam in rows}
        order = sorted(((ordinal, cam, row) for cam, items in rows.items() for row, ordinal in items))
        with self.open(obj) as stream:
            position = None
            for ordinal, cam, row in order:
                offset, size = int(offsets[ordinal]), int(tables[cam]["size"][ordinal])
                if position != offset:
                    stream.seek(offset)
                data = stream.read(size)
                if len(data) != size:
                    raise IngestionError(f"video.h265 chunk {segment}: frame {ordinal} is {len(data)} bytes, index says {size}")
                position = offset + size
                yield cam, row, data
