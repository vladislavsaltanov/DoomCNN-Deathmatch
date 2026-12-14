import glob, json, os, sys
sys.path.insert(0, 'scripts/dm')
import numpy as np
from falsifier_rf2o import load_dump_episodes, gate_labels

def ep_stats(d):
    vis = d['n_vis_bots'] > 0
    aim = vis & (d['aim_err_deg'] >= 0) & (d['aim_err_deg'] <= 5.0)
    fire = d['executed_action'][:, 2].astype(int) > 0
    # segments of visibility (encounters with >=5 step gaps merged)
    enc = 0; in_enc = False; gap = 0
    for v in vis:
        if v:
            if not in_enc:
                enc += 1; in_enc = True
            gap = 0
        elif in_enc:
            gap += 1
            if gap > 10:
                in_enc = False; gap = 0
    lab = gate_labels(d['pose'].astype(float), d['enemy_any'].astype(bool), d['life_reset'].astype(bool))
    stuck = float((lab == 1).sum() / max((lab >= 0).sum(), 1))
    return dict(
        T=len(vis), frags=float(d['frags'][-1]), deaths=float(d['deaths'][-1]),
        stuck17=round(stuck, 4),
        encounter_rate=round(float(vis.mean()), 4), encounters=enc,
        vis_steps=int(vis.sum()), aim_steps=int(aim.sum()),
        aim_frac_of_vis=round(float(aim.sum() / max(vis.sum(), 1)), 4),
        aim_err_med_vis=round(float(np.median(d['aim_err_deg'][vis])), 2) if vis.any() else None,
        fire_recall_when_aimed=round(float(fire[aim].mean()), 4) if aim.any() else None,
        shots=int(fire.sum()), hits=int(d['hit_event'].sum()),
        hits_per_shot=round(float(d['hit_event'].sum() / max(fire.sum(), 1)), 4),
        damage_per_encounter=round(float(d['damage_dealt'].sum() / max(enc, 1)), 2),
        weapon_at_fight={str(k): int(v) for k, v in zip(*np.unique(d['weapon'][vis], return_counts=True))} if vis.any() else {},
    )

files = sorted(glob.glob('data/dm_traces_geoloop/*.npz'))
rows = {}
for f in files:
    d = np.load(f)
    name = os.path.basename(f)[:-4]
    mp = name.rsplit('_', 1)[0]
    rows.setdefault(mp, []).append(dict(seed=int(name.rsplit('_', 1)[1]), **ep_stats(d)))

def agg(eps):
    keys = ('encounter_rate', 'aim_frac_of_vis', 'hits_per_shot', 'damage_per_encounter', 'frags')
    out = {k: round(float(np.mean([e[k] for e in eps])), 4) for k in keys}
    fr = [e['fire_recall_when_aimed'] for e in eps if e['fire_recall_when_aimed'] is not None]
    out['fire_recall_when_aimed'] = round(float(np.mean(fr)), 4) if fr else None
    out['n_eps'] = len(eps)
    out['mobile_noncat_n'] = int(sum(1 for e in eps if e['stuck17'] < 0.30))
    return out

res = {}
for mp, eps in sorted(rows.items()):
    mobile = [e for e in eps if e['stuck17'] < 0.30]
    res[mp] = dict(all=agg(eps), mobile_noncat=agg(mobile) if mobile else None)
    print(mp, res[mp], flush=True)
res['_episodes'] = rows
json.dump(res, open('reports/dm/geoloop_funnel.json', 'w'), indent=1)
print('saved reports/dm/geoloop_funnel.json')
