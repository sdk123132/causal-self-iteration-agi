"""PC 多项目并行资源门（只读）。

owner 2026-12-09 批准：启动新单元前必须通过本门；不满足则排队，不得硬跑、不得降门。
阈值（owner 2026-12-09 定）：可用物理内存 ≥ 3 GiB；CPU 总占用 ≤ 70%；
目标 NVIDIA GPU 利用率 ≤ 80% 且显存余量 ≥ 2048 MiB。

用法：
    python scripts/pc_resource_gate.py                # 全部门
    python scripts/pc_resource_gate.py --no-gpu       # 本项目 D 层为符号实验，不申请 GPU
退出码：0 通过；1 不通过；2 参数错误。

本脚本零写入：只读系统计数器与 nvidia-smi，不写任何文件。
Windows 上没有 CUDA MPS，无法给单进程硬切 GPU 显存；本门只做「启动前准入」，
并行项目之间的 GPU 隔离仍靠 CUDA_VISIBLE_DEVICES 与时间片串行。
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wintypes
import datetime as dt
import json
import subprocess
import sys
import time

GIB = 1024 ** 3


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def memory_snapshot() -> dict:
    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx 调用失败")
    return {
        "total_gib": round(status.ullTotalPhys / GIB, 2),
        "avail_gib": round(status.ullAvailPhys / GIB, 2),
        "load_pct": int(status.dwMemoryLoad),
        "commit_avail_gib": round(status.ullAvailPageFile / GIB, 2),
    }


def _system_times() -> tuple[int, int, int]:
    idle, kernel, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
    if not ctypes.windll.kernel32.GetSystemTimes(
            ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        raise OSError("GetSystemTimes 调用失败")

    def value(handle: wintypes.FILETIME) -> int:
        return (handle.dwHighDateTime << 32) | handle.dwLowDateTime

    return value(idle), value(kernel), value(user)


def cpu_busy_pct(interval: float) -> float:
    idle0, kernel0, user0 = _system_times()
    time.sleep(interval)
    idle1, kernel1, user1 = _system_times()
    total = (kernel1 - kernel0) + (user1 - user0)
    if total <= 0:
        return 0.0
    idle = idle1 - idle0
    return round(max(0.0, min(100.0, (1.0 - idle / total) * 100.0)), 1)


def gpu_snapshot() -> list[dict]:
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        name, util, used, total = parts
        try:
            util_f, used_i, total_i = float(util), int(used), int(total)
        except ValueError:
            continue
        gpus.append({"name": name, "util_pct": util_f, "mem_used_mib": used_i,
                     "mem_total_mib": total_i, "mem_free_mib": total_i - used_i})
    return gpus


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-mem-gib", type=float, default=3.0)
    parser.add_argument("--max-cpu-pct", type=float, default=70.0)
    parser.add_argument("--max-gpu-pct", type=float, default=80.0)
    parser.add_argument("--min-gpu-free-mib", type=int, default=2048)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--no-gpu", action="store_true",
                        help="本项目 D 层为符号实验、不申请 GPU 时使用")
    args = parser.parse_args()
    if args.interval <= 0 or args.min_mem_gib < 0:
        print("参数错误：interval 必须为正、min-mem-gib 不得为负", file=sys.stderr)
        return 2

    mem = memory_snapshot()
    cpu = cpu_busy_pct(args.interval)
    checks = {
        "mem_ok": mem["avail_gib"] >= args.min_mem_gib,
        "cpu_ok": cpu <= args.max_cpu_pct,
    }
    gpus = [] if args.no_gpu else gpu_snapshot()
    if args.no_gpu:
        checks["gpu_ok"] = True
        checks["gpu_skipped"] = True
    elif not gpus:
        checks["gpu_ok"] = False
        checks["gpu_error"] = "nvidia-smi 不可用或无输出（fail-closed）"
    else:
        checks["gpu_ok"] = all(
            g["util_pct"] <= args.max_gpu_pct and g["mem_free_mib"] >= args.min_gpu_free_mib
            for g in gpus
        )

    report = {
        "now": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "thresholds": {
            "min_mem_gib": args.min_mem_gib,
            "max_cpu_pct": args.max_cpu_pct,
            "max_gpu_pct": args.max_gpu_pct,
            "min_gpu_free_mib": args.min_gpu_free_mib,
        },
        "memory": mem,
        "cpu_busy_pct": cpu,
        "gpus": gpus,
        "checks": checks,
        "pass": all(v for k, v in checks.items() if k.endswith("_ok")),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
