from typing import Dict
from pathlib import Path
import json

import numpy as np
from scipy.interpolate import CubicSpline
from loguru import logger


class JsonStreamWriter:
    def __init__(
        self,
        file_path,
        mode="array",
        ensure_ascii=False,
        indent=None,
    ):
        if mode not in {"array", "jsonl"}:
            raise ValueError("mode must be 'array' or 'jsonl'")
        self.file_path = Path(file_path)
        self.mode = mode
        self.ensure_ascii = ensure_ascii
        self.indent = indent
        self._file = None
        self._is_first = True

    def _ensure_open(self):
        if self._file is not None:
            return
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.file_path, "w", encoding="utf-8")
        if self.mode == "array":
            self._file.write("[")

    def write(self, item):
        self._ensure_open()
        if self.mode == "jsonl":
            self._file.write(
                json.dumps(item, ensure_ascii=self.ensure_ascii, indent=self.indent)
            )
            self._file.write("\n")
            return

        if not self._is_first:
            self._file.write(",")
        if self.indent is not None:
            self._file.write("\n")
        self._file.write(
            json.dumps(item, ensure_ascii=self.ensure_ascii, indent=self.indent)
        )
        self._is_first = False

    def flush(self):
        if self._file is not None:
            self._file.flush()

    def close(self):
        if self._file is None:
            return
        if self.mode == "array":
            if self.indent is not None and not self._is_first:
                self._file.write("\n")
            self._file.write("]")
        self._file.close()
        self._file = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


class ControlRecorder:
    def __init__(self, out_dir=None, start_idx=0, prefix="record"):
        self.idx = 0
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.writer = None
        self.prefix = prefix

    def open(self):
        if self.writer is not None:
            self.writer.close()
        self.cur_file_path = self.out_dir / f"{self.prefix}-{self.idx:04d}.jsonl"
        self.writer = JsonStreamWriter(self.cur_file_path, mode="jsonl")

    def record(self, data: Dict):
        self.writer.write(data)


def check_gap_is_too_large(l_qs, r_qs, threshold=1):
    l_qs = np.array(l_qs)
    r_qs = np.array(r_qs)
    diff = np.abs(r_qs - l_qs)
    max_diff = np.max(diff)
    if (diff >= threshold).any():
        return True, max_diff
    else:
        return False, max_diff


def cubic_spline_trajectory(
    q_start, q_target, start_timestamp=0, end_timestamp=1, num_points=3
):
    logger.error(f"start_timestamp: {start_timestamp}, end_timestamp: {end_timestamp}")
    t = np.linspace(start_timestamp.timestamp(), end_timestamp.timestamp(), num_points)
    cs = CubicSpline(
        [start_timestamp.timestamp(), end_timestamp.timestamp()],
        [q_start, q_target],
        # bc_type=((1, 0.0), (1, 0.0))  # 起点/终点速度 = 0
    )
    q = cs(t)
    qd = cs(t, 1)  # 一阶导（速度）
    qdd = cs(t, 2)  # 二阶导（加速度）
    # return q, qd, qdd
    return t, q
