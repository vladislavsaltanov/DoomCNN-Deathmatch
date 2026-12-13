"""MAP23 catastrophe diagnosis: why escape latch fails there. Rollout escape-ON
agent on cat/control seeds, log stk_cnt, latch state, fire veto, enemy presence."""
import json
from dataclasses import replace

import numpy as np
import torch

from doomagent.dm.agent import DMAgent
from doomagent.dm.config import DM
from doomagent.dm.env import DeathmatchEnv
from doomagent.dm.evaluate import stuck_steps
from doomagent.dm.model import load_model
from doomagent.variants import Variant

CKPT = 'runs/dm/triloop_ppo/step_00602k.pt'
WAD = 'data/dm/obsidian_dm_v1.wad'
SEEDS = [53001, 53010, 53016, 53019, 53031, 53036, 53037, 53000, 53002]


def run(seed, agent):
    cfg = replace(DM, map='map23')
    v = Variant('obs_map23', pwads=(WAD,), split='train', kind='map', doom_map='map23')
    env = DeathmatchEnv(cfg, v)
    obs = env.reset(seed)
    agent.reset()
    pos, enemy, first = [], [], []
    cnts, latched, fires = [], [], []
    done = False
    while not done:
        act = agent.act(obs.frames, obs.vec, obs.first)
        p = env.privileged()
        cnts.append(float(agent.h.stk_cnt[0]) if agent.h is not None and agent.h.stk_cnt is not None else 0.0)
        latched.append(bool(agent._esc_latched))
        fires.append(act[2] > 0)
        pos.append((p.px, p.py))
        enemy.append(any(l.object_name == 'DoomPlayer' for l in p.labels))
        first.append(bool(obs.first))
        obs, _, done = env.step(act)
    env.close()
    cnts = np.array(cnts); latched = np.array(latched); fires = np.array(fires)
    enemy = np.array(enemy)
    stuck_share = stuck_steps(pos, enemy, first) / max(len(pos), 1)
    fire_win = np.array([fires[max(0, t - 15):t + 1].any() for t in range(len(fires))])
    return dict(seed=seed, stuck_share=float(stuck_share), max_cnt=float(cnts.max()),
                frac_cnt_ge8=float((cnts >= 8).mean()), frac_latched=float(latched.mean()),
                frac_cnt8_fireveto=float(((cnts >= 8) & fire_win).mean()),
                frac_enemy=float(enemy.mean()),
                cnt_ge8_noenemy_frac=float(((cnts >= 8) & ~enemy).sum() / max(1, (cnts >= 8).sum())))


def main():
    model = load_model(CKPT, DM)
    agent = DMAgent(model, escape=True)
    out = [run(s, agent) for s in SEEDS]
    for o in out:
        print(o, flush=True)
    with open('reports/dm/diag_map23_cats.json', 'w') as fh:
        json.dump(out, fh, indent=1)


if __name__ == '__main__':
    main()
