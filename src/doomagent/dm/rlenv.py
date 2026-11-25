"""E6, the game side of PPO (no torch here: one process per match stream, dm.ppo drives them).

A Runner plays the actions it is given. Every observation it returns carries, besides what the agent sees (the
newest frame, the vector, first), what only training reads: the teacher's label of this state (DMTeacher in the
shadow, for the kickstarting loss), the targets of the auxiliary and spatial heads in the recorder's format, the
critic's privileged vector, and the reward parts of the step that led to it. Labels and positions are read for the
reward, the targets and the critic only; the policy gets frames and the vector.
"""
import math
from collections import deque

import numpy as np

from doomagent.dm.auxtargets import DEPTH_SHAPE, POS_CELL, POS_NX, POS_NY, POS_ORIGIN, aux_step
from doomagent.dm.config import BOT, DM, MODES, TIC_RATE
from doomagent.dm.evaluate import STUCK_DIST, STUCK_STEPS, nearest_bot
from doomagent.dm.spatial import MAP_N, egomap
from doomagent.dm.teacher import DMTeacher, visible_bots
from doomagent.variants import BASE

# raw parts of a step's reward; dm.ppo weighs them (frags count 1, the rest is shaping)
PARTS = ('frag', 'death', 'damage', 'item', 'weapon', 'stuck', 'explore', 'linger', 'territory', 'blind_fire',
         'region', 'region_stay')
N_PARTS = len(PARTS)
STUCK, EXPLORE, LINGER, TERRITORY, BLIND_FIRE, REGION, REGION_STAY = (
    PARTS.index(k) for k in ('stuck', 'explore', 'linger', 'territory', 'blind_fire', 'region', 'region_stay'))
CELL = 128.0          # map units: the exploration grid
REVISIT_STEPS = 262   # 30 s: a cell left this long ago counts as new again (items respawn in 30 s)
LINGER_STEPS = 44     # 5 s ...
LINGER_DIST = 128.0   # ... spent within this distance with no bot around is lingering
TERRITORY_STEPS = 88   # 10 s ...
TERRITORY_DIST = 192.0  # ... spent within this distance, bots in sight or not: holding one small patch
# (the teacher does it in 15 % of steps, the DAgger student in 34 %)
REGION_SIZE = 384.0   # map units: a region is about a room
REGION_STAY_STEPS = 262  # 30 s ...
REGION_STAY_SHARE = 0.95  # ... with this share of the steps in one region is holding it
RARE_SHARE = 0.25     # a region with fewer steps than this share of the mean region is rare
PRIV_NAMES = ('time', 'frags', 'deaths', 'lead', 'health', 'armor', 'ready', 'bots_seen', 'seen_dist', 'bot_dist',
              'bots_near', 'x', 'y', 'cos', 'sin', 'stuck') + tuple('mode_' + m for m in MODES)
PRIV_DIM = len(PRIV_NAMES)
FAR = 2048.0   # map units: distances are divided by this and capped at 1
NEAR = 512.0   # bots closer than this count as near


def match_steps(cfg=DM):
    return int(round(cfg.timelimit * 60 * TIC_RATE / cfg.frame_skip))


def step_parts(p, q, new_life, frag):
    # raw reward parts of one step from the privileged data before (p) and after (q) it: frags (a suicide is -1),
    # a death, damage dealt, an item picked up (the evaluator's rule: health, ammo of the same weapon or armor
    # rose), a weapon not owned before; 'stuck', 'explore' and 'linger' are set by the Runner when the next
    # observation arrives
    died = float(q.deaths > p.deaths)
    damage = max(float(q.damage - p.damage), 0.0)
    item = weapon = 0.0
    if not new_life:  # a respawn refills health and resets the weapons: not a pickup
        same = q.weapon == p.weapon
        item = float(q.health > p.health or (same and q.ammo > p.ammo) or q.armor > p.armor)
        weapon = float(sum(o > 0 for o in q.owned[2:]) > sum(o > 0 for o in p.owned[2:]))
    out = np.zeros(N_PARTS, np.float32)
    out[:5] = frag, died, damage, item, weapon
    return out


def moved_less(hist, steps, dist):
    # hist: (x, y, bot or life start) of the last observations; True when the last `steps` of them had no bot and
    # no respawn and the player is less than dist from where it was `steps` observations ago
    if len(hist) <= steps or any(e for _, _, e in list(hist)[-steps:]):
        return False
    (x0, y0, _), (x1, y1, _) = hist[-steps - 1], hist[-1]
    return math.hypot(x1 - x0, y1 - y0) < dist


def stayed(track, steps, dist):
    # track: (x, y, life start) of the last observations; True when the player is less than dist from where it was
    # `steps` observations ago and no respawn came in between
    if len(track) <= steps or any(f for _, _, f in list(track)[-steps:]):
        return False
    (x0, y0, _), (x1, y1, _) = track[-steps - 1], track[-1]
    return math.hypot(x1 - x0, y1 - y0) < dist


class Regions:
    # regions of REGION_SIZE, counted over all matches per map key (count-based exploration, Bellemare et
    # al. 2016). step() gives (entry, stay): entry is 1 when the player walks into a rare region (its steps below
    # RARE_SHARE of the mean of the regions it has been in on that map), at most once per REVISIT_STEPS;
    # stay is 1 while the last REGION_STAY_STEPS of this match were almost all in one region.
    def __init__(self):
        self.counts = {}
        self.reset()

    def reset(self, key='base'):
        # a new match: per-map region counts stay, per-match tracking resets
        self.key = key
        self.cur, self.recent, self.paid, self.t = None, deque(maxlen=REGION_STAY_STEPS), {}, 0

    def rare(self, r):
        counts = self.counts.get(self.key)
        if not counts:
            return False
        mean = sum(counts.values()) / len(counts)
        return counts.get(r, 0) < RARE_SHARE * mean

    def step(self, x, y, first):
        r = (int(x // REGION_SIZE), int(y // REGION_SIZE))
        counts = self.counts.setdefault(self.key, {})
        entry = 0.0
        if (r != self.cur and self.cur is not None and not first and self.rare(r)
                and self.t - self.paid.get(r, -REVISIT_STEPS - 1) > REVISIT_STEPS):
            entry = 1.0
            self.paid[r] = self.t
        if first:
            self.recent.clear()
        self.cur, self.t = r, self.t + 1
        counts[r] = counts.get(r, 0) + 1
        self.recent.append(r)
        stay = len(self.recent) == REGION_STAY_STEPS and self.recent.count(r) >= REGION_STAY_SHARE * REGION_STAY_STEPS
        return entry, float(stay)


def explore_step(visits, x, y, t):
    # 1 when the player enters a CELL it has not been in for REVISIT_STEPS (or ever this match), then marks it
    cell = (int(x // CELL), int(y // CELL))
    new = t - visits.get(cell, -REVISIT_STEPS - 1) > REVISIT_STEPS
    visits[cell] = t
    return float(new)


def stuck_now(hist):
    # the evaluator's stuck rule (dm.evaluate.stuck_steps) one step at a time: moved less than STUCK_DIST over the
    # last STUCK_STEPS with no bot and no respawn
    return moved_less(hist, STUCK_STEPS, STUCK_DIST)


def critic_vec(p, mode, step, stuck, cfg=DM, map_pose=True):
    # what the critic knows beyond the agent's input, scaled to about [-1, 1]: time left, the score against the
    # best bot, bots seen and bots anywhere (behind walls too), the place (zeroed when map_pose=False) and heading,
    # and the teacher's mode
    seen = visible_bots(p.labels, p.px, p.py, cfg.width, p.vis_px, cfg.min_vis_px)
    dists = [math.hypot(o.x - p.px, o.y - p.py) for o in p.objects if o.name == BOT]
    bots = [float(f) for f in p.player_frags[1:]]
    a = math.radians(p.angle)
    px_norm = (p.px - POS_ORIGIN[0]) / (POS_NX * POS_CELL) if map_pose else 0.0
    py_norm = (p.py - POS_ORIGIN[1]) / (POS_NY * POS_CELL) if map_pose else 0.0
    v = [step / match_steps(cfg), p.frags / 20.0, p.deaths / 10.0,
         float(np.clip((p.frags - max(bots, default=0.0)) / 10.0, -2.0, 2.0)), p.health / 100.0, p.armor / 200.0,
         float(p.attack_ready), len(seen) / 7.0, min([e.dist for e in seen] + [FAR]) / FAR, min(dists + [FAR]) / FAR,
         sum(d < NEAR for d in dists) / 7.0, px_norm, py_norm, math.cos(a), math.sin(a), float(stuck)]
    onehot = [float(m == mode) for m in MODES]
    return np.array(v + onehot, np.float32)


class Runner:
    # one stream of matches: a variant (the base map with base_share, else a train variant) and a seed drawn per
    # match from its own generator; start() begins a match, step(action) plays one step. Both return the record
    # of the observation the next action is chosen on; a step that ends the match returns the next match's first
    # record with done=True and the finished match's numbers in 'match'.
    # live: a folder (dm.livetap.LIVE_DIR) where the games are shown on the dashboard, as `name`
    # warp_p: the chance that a match or a life starts at a random walkable spot instead of the game's spawn
    # (training only, the env needs cfg.cheats): the player then sees the places it would never walk to
    def __init__(self, cfg, variants, seeds, rng_seed, base_share=0.5, env_factory=None, teacher=None, live=None,
                 name=None, warp_p=0.0, map_pose=True):
        if env_factory is None:
            from doomagent.dm.env import DeathmatchEnv
            env_factory = DeathmatchEnv
        self.cfg, self.seeds, self.base_share, self.env_factory = cfg, list(seeds), base_share, env_factory
        self.base = [v for v in variants if v.name == BASE.name]
        self.other = [v for v in variants if v.name != BASE.name]
        self.rng = np.random.default_rng(rng_seed)
        self.teacher = DMTeacher(cfg) if teacher is None else teacher
        self.env, self.hist, self.stats, self.t = None, deque(maxlen=LINGER_STEPS + 1), None, 0
        self.visits, self.track = {}, deque(maxlen=TERRITORY_STEPS + 1)
        self.regions, self.warp_p, self.wrng = Regions(), warp_p, np.random.default_rng(rng_seed + 7919)
        self.map_pose = map_pose
        self.tap = None
        if live:
            from doomagent.dm.livetap import LiveTap
            self.tap = LiveTap(live, every_s=0.25, worker=name, cfg=cfg)

    def _pick(self):
        if self.base and (not self.other or self.rng.random() < self.base_share):
            v = self.base[0]
        else:
            v = self.other[int(self.rng.integers(len(self.other)))]
        return v, int(self.seeds[int(self.rng.integers(len(self.seeds)))])

    def start(self, parts=None, done=False, match=None):
        v, seed = self._pick()
        if self.env is not None:
            self.env.close()
        self.env = self.env_factory(self.cfg, v)
        obs = self._maybe_warp(self.env.reset(seed))
        self.teacher.reset()
        self.regions.reset(v.name)
        self.hist.clear()
        self.track.clear()
        self.visits = {}
        self.t = 0
        self.stats = dict(variant=v.name, seed=seed, parts=np.zeros(N_PARTS, np.float64))
        return self._observe(obs, np.zeros(N_PARTS, np.float32) if parts is None else parts, done, match)

    def step(self, action):
        p = self.env.privileged()
        action = tuple(int(x) for x in action)
        if self.tap is not None:  # what the network plays (no teacher on the picture)
            self.tap(self.env, p, None, None, action, dict(seed=self.stats['seed'], step=self.t,
                                                          variant=self.stats['variant']))
        obs, r, done = self.env.step(action)
        q = self.env.privileged()
        parts = step_parts(p, q, obs.first, r)
        # fire pressed with no bot in sight (as the teacher sees them): shooting at nothing; the teacher never does
        parts[BLIND_FIRE] = float(action[2] == 1 and not visible_bots(p.labels, p.px, p.py, self.cfg.width, p.vis_px,
                                                                         self.cfg.min_vis_px))
        self.t += 1
        if done:
            self.stats['parts'] += parts
            match = self._summary(q)
            if self.tap is not None:
                self.tap.match_done(match['seed'], frags=match['frags'], deaths=match['deaths'],
                                    best_bot=match['best_bot'], first=match['frags'] > match['best_bot'])
            return self.start(parts, True, match)
        if obs.first:  # a new life
            obs = self._maybe_warp(obs)
        rec = self._observe(obs, parts, False, None)  # sets the stuck part
        self.stats['parts'] += parts
        return rec

    def _maybe_warp(self, obs):
        if self.warp_p <= 0.0 or self.wrng.random() >= self.warp_p:
            return obs
        from doomagent.dm.nav import nav_for
        nav = nav_for(self.env.sectors)
        ii, jj = np.nonzero(nav.walk)
        k = int(self.wrng.integers(len(ii)))
        return self.env.teleport(nav.x0 + (jj[k] + 0.5) * nav.cell, nav.y0 + (ii[k] + 0.5) * nav.cell)

    def _summary(self, q):
        s, n = self.stats, max(self.t, 1)
        bots = [float(f) for f in q.player_frags[1:]]
        return dict(variant=s['variant'], seed=s['seed'], length=self.t, frags=float(q.frags),
                    deaths=float(q.deaths), best_bot=max(bots, default=0.0), stuck_share=float(s['parts'][STUCK] / n),
                    parts={k: float(x) for k, x in zip(PARTS, s['parts'])})

    def _observe(self, obs, parts, done, match):
        p, c, t = self.env.privileged(), self.cfg, self.teacher
        label = tuple(int(x) for x in t(obs, p))
        enemy_x, items, depth = aux_step(p, c)
        self.hist.append((p.px, p.py, obs.first or nearest_bot(p.labels, p.px, p.py, c.width) is not None))
        self.track.append((p.px, p.py, obs.first))
        stuck = moved_less(self.hist, STUCK_STEPS, STUCK_DIST)
        if self.t:  # at a match start the parts are the last step's of the match before
            parts[STUCK] = float(stuck)
            parts[EXPLORE] = explore_step(self.visits, p.px, p.py, self.t)
            parts[LINGER] = float(moved_less(self.hist, LINGER_STEPS, LINGER_DIST))
            parts[TERRITORY] = float(stayed(self.track, TERRITORY_STEPS, TERRITORY_DIST))
            parts[REGION], parts[REGION_STAY] = self.regions.step(p.px, p.py, obs.first)
        else:
            self.regions.step(p.px, p.py, True)
            explore_step(self.visits, p.px, p.py, self.t)
        mode = getattr(t, 'mode', 'patrol')
        goal = getattr(t, 'goal', None)
        nav = getattr(t, 'nav', None)
        return dict(
            frame=np.ascontiguousarray(obs.frames[-1]), vec=obs.vec, first=bool(obs.first),
            label=np.array(label, np.int64), mode=MODES.index(mode),
            pose=np.array([p.px, p.py, p.angle], np.float32), bot_visible=enemy_x >= 0, enemy_x=int(enemy_x),
            items=np.asarray(items, bool), depth_ok=depth is not None,
            depth=np.zeros(DEPTH_SHAPE, np.uint8) if depth is None else np.asarray(depth, np.uint8),
            map_ok=nav is not None,
            egomap=egomap(nav, p.px, p.py, p.angle) if nav is not None else np.zeros((MAP_N, MAP_N), bool),
            goal=np.array(goal[:2] if goal is not None and mode != 'combat' else (np.nan, np.nan), np.float32),
            critic=critic_vec(p, mode, self.t, stuck, c, map_pose=self.map_pose), parts=parts, done=bool(done), match=match)

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


def worker(conn, cfg, variants, seeds, rng_seed, base_share, live=None, name=None, warp_p=0.0, map_pose=True):
    # a spawn process: ('start', None) or ('step', action) -> a record; ('close', None) ends it
    import doomagent.env  # noqa: F401  the Windows timer fixes, before any game starts
    runner = Runner(cfg, variants, seeds, rng_seed, base_share, live=live, name=name, warp_p=warp_p, map_pose=map_pose)
    try:
        while True:
            cmd, arg = conn.recv()
            if cmd == 'start':
                conn.send(runner.start())
            elif cmd == 'step':
                conn.send(runner.step(arg))
            else:
                break
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        runner.close()
