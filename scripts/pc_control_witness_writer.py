# -*- coding: utf-8 -*-
"""0489 PC 控制面见证写入者（0488 §5 冻结值）。

读 logs/automation/round.lock(token,ts)、auto-state.json(jobs running)、ROOT/STOP，
每 10s 刷新 logs/automation/pc_witness/<run_id>.json；读取/刷新异常 host_ok=false 仍写见证。
seq 从状态侧档 last_seq+1（状态临界区 msvcrt.locking 对 .state.lock，Windows OS 字节锁）。
不写研究状态、不调用 auto_research.py、不推进 last_seq（只有读取器推进）。
"""
import argparse
import json
import msvcrt
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
WITNESS_SCHEMA = 'causal-rsi-pc-host-witness-v1'


def iso_now():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec='seconds')


def refresh_once(run_id, token, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    state_path = out.with_name(out.stem + '.state.json')
    lock_path = out.with_name(out.stem + '.state.lock')
    host_ok = True
    jobs = []
    stop_present = False
    lock_ts = None
    try:
        lock = json.loads((ROOT / 'logs/automation/round.lock').read_bytes())
        if type(lock) is not dict or lock.get('token') != token:
            host_ok = False
        lock_ts = lock.get('ts') if type(lock) is dict else None
        state_file = ROOT / 'auto-state.json'
        state = json.loads(state_file.read_bytes()) if state_file.exists() else {'jobs': {}}
        jobs = [name for name, value in state.get('jobs', {}).items() if type(value) is dict and value.get('status') == 'running']
        stop_present = (ROOT / 'STOP').exists()
    except Exception:
        host_ok = False
    handle = open(lock_path, 'a+b')
    try:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        last_seq = 0
        terminal = False
        if state_path.exists():
            try:
                state = json.loads(state_path.read_bytes())
                if type(state) is dict:
                    last_seq = state.get('last_seq', 0)
                    terminal = state.get('terminal', False)
                    if type(last_seq) is not int or last_seq < 0 or type(terminal) is not bool:
                        host_ok = False
                        last_seq = 0
                        terminal = False
            except Exception:
                host_ok = False
        witness = {'schema': WITNESS_SCHEMA, 'run_id': run_id, 'token': token, 'lock_ts': lock_ts, 'jobs_running': jobs, 'stop_present': stop_present, 'host_ok': host_ok, 'observed_at': iso_now(), 'seq': last_seq + 1, 'terminal': terminal}
        temporary = out.with_name(out.name + '.tmp')
        temporary.write_bytes((json.dumps(witness, ensure_ascii=False, sort_keys=True, indent=1) + '\n').encode('utf-8'))
        os.replace(temporary, out)
        with out.with_name(out.stem + '.jsonl').open('a', encoding='utf-8') as log:
            log.write(json.dumps(witness, ensure_ascii=False, sort_keys=True) + '\n')
    finally:
        try:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            handle.close()
    return witness


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--token', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--loop', action='store_true')
    parser.add_argument('--interval', type=float, default=10.0)
    args = parser.parse_args()
    if args.loop:
        while True:
            witness = refresh_once(args.run_id, args.token, args.out)
            print(json.dumps({'seq': witness['seq'], 'host_ok': witness['host_ok']}, ensure_ascii=False), flush=True)
            time.sleep(args.interval)
    witness = refresh_once(args.run_id, args.token, args.out)
    print(json.dumps(witness, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
