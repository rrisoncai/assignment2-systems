"""Measure backward/NCCL kernel overlap in exported Nsight SQLite traces.

Usage: python scripts/analyze_ddp_overlap.py RESULTS_DIRECTORY
Expects naive.sqlite and overlap.sqlite exported with `nsys export --type sqlite`.
"""

import argparse
import csv
import json
import re
import sqlite3
from pathlib import Path


def merge(intervals):
    merged = []
    for start, end in sorted(intervals):
        assert end >= start
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def intersection_duration(left, right):
    left, right = merge(left), merge(right)
    i = j = total = 0
    while i < len(left) and j < len(right):
        total += max(0, min(left[i][1], right[j][1]) - max(left[i][0], right[j][0]))
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return total


def analyze(path):
    with sqlite3.connect(path) as con:
        strings = dict(con.execute("SELECT id, value FROM StringIds"))
        ranges = [
            (start, end, text or strings.get(text_id, ""), tid)
            for start, end, text, text_id, tid in con.execute(
                "SELECT start, end, text, textId, globalTid FROM NVTX_EVENTS WHERE end IS NOT NULL"
            )
        ]
        kernels = con.execute("""
            SELECT k.start, k.end, k.globalPid, k.deviceId, k.shortName, r.start
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
              ON k.correlationId = r.correlationId
             AND k.globalPid = (r.globalTid & -16777216)
        """).fetchall()
        count = con.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
        assert len(kernels) == count, "Missing or duplicate runtime-to-kernel correlations"

    rows = []
    for start, end, name, tid in ranges:
        match = re.fullmatch(r"rank_(\d+)/step_(\d+)", name)
        if not match:
            continue
        rank, step = map(int, match.groups())
        # Nsight encodes the thread id in the low 24 bits of globalTid.
        pid = tid & -16777216
        backward = [
            (s, e) for s, e, text, t in ranges
            if text == f"rank_{rank}/backward" and (t & -16777216) == pid
            and start <= s <= e <= end
        ]
        assert len(backward) == 1, (rank, step, backward)
        bs, be = backward[0]
        selected = [k for k in kernels if k[2] == pid and start <= k[5] < end]
        devices = {k[3] for k in selected}
        assert len(devices) == 1, devices
        compute = [(s, e) for s, e, _, _, short, launch in selected
                   if bs <= launch < be and "nccl" not in strings[short].lower()]
        communication = [(s, e) for s, e, _, _, short, _ in selected
                         if "nccl" in strings[short].lower()]
        assert compute and communication, (rank, step)
        active = sum(e - s for s, e in merge(compute))
        comm_active = sum(e - s for s, e in merge(communication))
        overlap = intersection_duration(compute, communication)
        assert 0 <= overlap <= min(active, comm_active)
        rows.append({
            "rank": rank, "device": devices.pop(), "step": step,
            "step_start_ms": start / 1e6, "step_end_ms": end / 1e6,
            "backward_kernel_count": len(compute), "nccl_kernel_count": len(communication),
            "backward_gpu_active_ms": active / 1e6,
            "nccl_gpu_active_ms": comm_active / 1e6,
            "backward_nccl_overlap_ms": overlap / 1e6,
            "backward_active_overlap_percent": 100 * overlap / active,
        })
    assert len(rows) == 6 and {(r["rank"], r["step"]) for r in rows} == {
        (rank, step) for rank in (0, 1) for step in range(3)
    }
    return sorted(rows, key=lambda row: (row["rank"], row["step"]))


def main():
    assert merge([(1, 4), (2, 5), (7, 9)]) == [(1, 5), (7, 9)]
    assert intersection_duration([(0, 5), (3, 8)], [(2, 4), (6, 10)]) == 4
    assert intersection_duration([(0, 1)], [(1, 2)]) == 0
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    rows = []
    summary = {"method": "Union intersection of backward compute and NCCL GPU kernel intervals on the same rank/device; backward kernels attributed by CUDA runtime launch time within the CPU NVTX backward range", "ranks": {}, "diagnostics": {}}
    for mode in ("naive", "overlap"):
        measured = analyze(directory / f"{mode}.sqlite")
        with sqlite3.connect(directory / f"{mode}.sqlite") as con:
            summary["diagnostics"][mode] = [
                {"severity": severity, "text": text, "global_pid": pid}
                for severity, text, pid in con.execute(
                    "SELECT severity, text, globalPid FROM DIAGNOSTIC_EVENT WHERE severity IN (2, 3)"
                )
            ]
        rows.extend({"mode": mode, **row} for row in measured)
        summary["ranks"][mode] = {}
        for rank in (0, 1):
            subset = [row for row in measured if row["rank"] == rank]
            summary["ranks"][mode][rank] = {
                field: sum(row[field] for row in subset) / len(subset)
                for field in ("backward_gpu_active_ms", "nccl_gpu_active_ms", "backward_nccl_overlap_ms", "backward_active_overlap_percent")
            }
    with (directory / "kernel_overlap.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (directory / "kernel_overlap.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
