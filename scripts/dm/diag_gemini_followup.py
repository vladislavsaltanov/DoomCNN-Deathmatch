"""Gemini follow-up (offline, 0 GPU): hits decomposition @fire + MAP20/80006 anatomy."""
import glob, json, os, sys
sys.path.insert(0, 'scripts/dm')
import numpy as np
from falsifier_rf2o import load_dump_episodes, gate_labels

eps = load_dump_episodes('data/dm_traces_geoloop')
print(f'eps={len(eps)}', flush=True)

# --- hits decomposition on fire steps (student dump) ---
rows = []
for ep in eps:
    d = np.load(f"data/dm_traces_geoloop/{ep['name']}.npz")
    fire = d['executed_action'][:, 2].astype(int) > 0
    # hit_event at t+1 lags shot at t by <=1 tick; attribute hit at t to fire at t-1 or t
    hit = d['hit_event'].astype(int)
    hit_attr = np.maximum(hit, np.roll(hit, 1)); hit_attr[0] = hit[0]
    for t in np.where(fire)[0]:
        rows.append((ep['map'], int(d['weapon'][t]), float(d['aim_err_deg'][t]),
                     float(d['min_bot_dist'][t]), int(d['n_vis_bots'][t] > 0), int(hit_attr[t]),
                     float(d['ammo'][t])))
print(f'fire steps={len(rows)}')
def rate(sel, name):
    h = [r[5] for r in rows if sel(r)]
    print(f'  {name}: n={len(h)} hit_rate={np.mean(h) if h else float("nan"):.4f}')
rate(lambda r: True, 'all fire')
for nm, lo, hi in [('aim<=5', 0, 5), ('aim5-14', 5, 14), ('aim14-45', 14, 45), ('aim>45', 45, 1e9)]:
    rate(lambda r, lo=lo, hi=hi: r[4] and lo < r[2] <= hi if lo else (r[4] and r[2] <= hi), nm)
rate(lambda r: not r[4], 'fire w/o visible bot (blind)')
rate(lambda r: r[1] == 2, 'pistol(slot2)')
rate(lambda r: r[1] != 2, 'non-pistol')
for nm, lo, hi in [('dist<256', 0, 256), ('dist256-768', 256, 768), ('dist>768', 768, 1e9)]:
    rate(lambda r, lo=lo, hi=hi: r[4] and lo <= r[3] < hi, nm)
# pistol vis steps by current-ammo (ownership proxy limitation noted in report)
pv = [(e, d) for e in eps for d in [np.load(f"data/dm_traces_geoloop/{e['name']}.npz")]]
n_pistol_vis = sum(int(((d['weapon'] == 2) & (d['n_vis_bots'] > 0)).sum()) for _, d in pv)
n_pistol_vis_ammo0 = sum(int(((d['weapon'] == 2) & (d['n_vis_bots'] > 0) & (d['ammo'] <= 0)).sum()) for _, d in pv)
print(f'pistol vis steps={n_pistol_vis}, of which current-ammo==0: {n_pistol_vis_ammo0} '
      f'(ownership of OTHER weapons NOT in dump fields - needs priv.owned, queued with shadow split)')

# --- MAP20/80006 anatomy ---
d = np.load('data/dm_traces_geoloop/map20_80006.npz')
lab = gate_labels(d['pose'].astype(float), d['enemy_any'].astype(bool), d['life_reset'].astype(bool))
pos = np.where(lab == 1)[0]
pol = d['policy_action']; exe = d['executed_action']
print(f"\nMAP20/80006: T={len(lab)} stuck windows={len(pos)} frags={d['frags'][-1]}")
print(' policy move dist on stuck windows:', {int(k): int(v) for k, v in zip(*np.unique(pol[pos, 0], return_counts=True))})
print(' policy turn dist on stuck windows:', {int(k): int(v) for k, v in zip(*np.unique(pol[pos, 1], return_counts=True))})
lat = d['esc_latched'].astype(bool)
spans = []
i = 0
while i < len(lat):
    if lat[i]:
        j = i
        while j < len(lat) and lat[j]:
            j += 1
        spans.append((i, j - i)); i = j
    else:
        i += 1
print(f' latch spans (start,len): {spans}')
print(' stk_cnt max on stuck:', float(d['stk_cnt'][pos].max()) if len(pos) else None,
      ' median:', float(np.median(d['stk_cnt'][pos])) if len(pos) else None)
if len(pos):
    t0 = pos[len(pos)//2]
    print(f' mid-stuck window @{t0}: policy moves {pol[t0-8:t0+9,0]} turns {pol[t0-8:t0+9,1]}')
