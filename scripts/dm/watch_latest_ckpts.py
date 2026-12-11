"""Snapshot PPO rolling latest.pt into step_XXXXk.pt files before it is overwritten.

Needed because with --no-eval the trainer never writes step_*.pt itself
(eval_now returns early on empty plan); latest.pt (every 25k) and state.pt
(every ckpt_every) are overwritten in place. latest.pt writes are atomic
(tmp + os.replace in _atomic_save), so copying externally is race-safe.
Saved model step = first update step crossing a multiple of 25000.
"""
import argparse
import json
import os
import shutil
import time


def last_log_step(log_path):
    step = 0
    with open(log_path, encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    step = int(json.loads(line).get('step', step))
                except Exception:
                    pass
    return step


def saved_step(log_step, every=25000, upd=2048):
    m = (log_step // every) * every
    if m == 0:
        m = every
    return ((m + upd - 1) // upd) * upd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='runs/dm/stage4_v1_ppo2')
    ap.add_argument('--total', type=int, default=500000)
    ap.add_argument('--interval', type=float, default=15.0)
    a = ap.parse_args()
    latest = os.path.join(a.dir, 'latest.pt')
    logp = os.path.join(a.dir, 'log.jsonl')
    seen = None
    while True:
        try:
            st = os.stat(latest)
            sig = (st.st_mtime, st.st_size)
        except OSError:
            sig = None
        step = last_log_step(logp) if os.path.exists(logp) else 0
        if sig is not None and sig != seen:
            dest = os.path.join(a.dir, 'step_%05dk.pt' % (saved_step(step) // 1000))
            if not os.path.exists(dest):
                tmp = dest + '.tmp'
                shutil.copy2(latest, tmp)
                os.replace(tmp, dest)
                print('snapshot', dest, 'log_step', step, 'mtime', sig[0], flush=True)
            seen = sig
        if step >= a.total:
            print('training log complete at step', step, 'watcher exits', flush=True)
            return
        time.sleep(a.interval)


if __name__ == '__main__':
    main()
