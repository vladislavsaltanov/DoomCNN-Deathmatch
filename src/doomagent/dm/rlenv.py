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

from doomagent.dm.actions import TURN_DEG
from doomagent.dm.auxtargets import DEPTH_SHAPE, POS_CELL, POS_NX, POS_NY, POS_ORIGIN, aux_step
from doomagent.dm.config import BOT, DM, HEALTH_ITEMS, MODES, TIC_RATE
from doomagent.dm.evaluate import STUCK_DIST, STUCK_STEPS, nearest_bot
from doomagent.dm.spatial import MAP_N, egomap
from doomagent.dm.teacher import DMTeacher, visible_bots
from doomagent.dm.weapons import strongest_weapon
from doomagent.variants import BASE

# raw parts of a step's reward; dm.ppo weighs them (frags count 1, the rest is shaping)
PARTS = (
    'frag', 'death', 'damage', 'item', 'weapon', 'stuck', 'explore', 'linger', 'territory', 'blind_fire',
    'region', 'region_stay', 'dmg_taken', 'weapon_switch', 'weak_weapon', 'medkit_low', 'medkit_mid',
    'medkit_search', 'medkit_high', 'medkit_approach', 'chase_find', 'chase_kill', 'rapid_hit', 'rapid_kill',
    'hesitate', 'osc', 'turn_smooth', 'strong_hit', 'strong_kill',
)
N_PARTS = len(PARTS)
(STUCK, EXPLORE, LINGER, TERRITORY, BLIND_FIRE, REGION, REGION_STAY, DMG_TAKEN, WEAPON_SWITCH, WEAK_WEAPON,
 MEDKIT_LOW, MEDKIT_MID, MEDKIT_SEARCH, MEDKIT_HIGH, MEDKIT_APPROACH, CHASE_FIND, CHASE_KILL, RAPID_HIT,
 RAPID_KILL, HESITATE, OSC, TURN_SMOOTH, STRONG_HIT, STRONG_KILL) = (
    PARTS.index(k) for k in PARTS[5:]
)
LOW_HP_THRESH = 55.0
MID_HP_THRESH = 70.0
HIGH_HP_THRESH = 80.0
MEDKIT_NORMAL = ('Medikit', 'Stimpack')
MEDKIT_SEARCH_CAP = 0.15
MEDKIT_APPROACH_R = 160.0
MEDKIT_APPROACH_STEP = 4.0
WEAK_WEAPON_LAG = 4
WEAPON_SWITCH_COOLDOWN = 4
WEAPON_SWITCH_MAX_PAID = 2
CHASE_TTL = 70
CHASE_MIN_STEPS = 6
CHASE_MIN_DIST = 96.0
CHASE_KILL_WINDOW = 45
CHASE_COOLDOWN = 40
RAPID_MAX_STREAK = 5
RAPID_IDLE_MAX = 2
HESITATE_STEPS = 4
RAPID_NO_ENEMY_RESET = 12
RAPID_MAX_MISSES = 2
OSC_BUF = 40
OSC_CELL = 64.0
OSC_SPAN = 96.0
OSC_MIN_LAG = 6
TURN_REV_MIN = 20.0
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
    item = weapon = dmg_taken = med_low = med_mid = med_high = 0.0
    if not new_life:  # a respawn refills health and resets the weapons: not a pickup
        same = q.weapon == p.weapon
        item = float(q.health > p.health or (same and q.ammo > p.ammo) or q.armor > p.armor)
        weapon = float(sum(o > 0 for o in q.owned[2:]) > sum(o > 0 for o in p.owned[2:]))
        if died == 0.0:
            dmg_taken = max(float(p.health - q.health), 0.0)
        if q.health > p.health:
            if p.health < LOW_HP_THRESH:
                med_low = 1.0
            elif p.health < MID_HP_THRESH:
                med_mid = 1.0
            elif p.health >= HIGH_HP_THRESH and q.health <= 100.0:
                med_high = 1.0
    out = np.zeros(N_PARTS, np.float32)
    out[:5] = frag, died, damage, item, weapon
    out[DMG_TAKEN] = dmg_taken
    out[MEDKIT_LOW], out[MEDKIT_MID], out[MEDKIT_HIGH] = med_low, med_mid, med_high
    return out


def _nearest_visible_bot(priv, width, min_vis_px):
    """Query: return (dist, (wx, wy)) for the nearest visible bot, or (None, None)."""
    bots = visible_bots(priv.labels, priv.px, priv.py, width, priv.vis_px, min_vis_px)
    if not bots:
        return None, None
    near = min(bots, key=lambda e: e.dist)
    for lb in priv.labels:
        if int(lb.object_id) == near.id:
            return near.dist, (lb.object_position_x, lb.object_position_y)
    return near.dist, None


def _nearest_item_dist(priv, names):
    """Query: return Euclidean distance to nearest active MapObject in names, or None."""
    dists = [math.hypot(o.x - priv.px, o.y - priv.py) for o in priv.objects if o.name in names]
    return min(dists) if dists else None


def _want_weapon(priv, enemy_dist):
    """Query: desired strongest weapon slot; returns current slot if inventory is empty."""
    if not priv.owned:
        return priv.weapon
    return strongest_weapon(priv.owned, priv.slot_ammo, enemy_dist)


def _oscillating(buf, px, py):
    """Query: True if span > 96 and current 64x64 cell was visited 6..40 steps ago after exiting it."""
    if len(buf) < OSC_MIN_LAG:
        return False
    xs = [pt[0] for pt in buf] + [px]
    ys = [pt[1] for pt in buf] + [py]
    if math.hypot(max(xs) - min(xs), max(ys) - min(ys)) <= OSC_SPAN:
        return False
    cell = (int(px // OSC_CELL), int(py // OSC_CELL))
    cells = [(int(x // OSC_CELL), int(y // OSC_CELL)) for x, y in buf]
    last_other = next((i for i in range(len(cells) - 1, -1, -1) if cells[i] != cell), -1)
    if last_other <= 0:
        return False
    n = len(cells)
    return any(cells[i] == cell and OSC_MIN_LAG <= (n - i) <= OSC_BUF for i in range(last_other))


def _turn_smooth_penalty(dyaw, prev_dyaw):
    """Query: non-combat camera jerkiness penalty (1.0 on >=20 deg reversal + quadratic delta)."""
    if prev_dyaw is None:
        return 0.0
    # Guard: penalize sharp reversals (>=20 deg each way) outside combat.
    rev = 1.0 if (dyaw * prev_dyaw < 0.0 and abs(dyaw) >= TURN_REV_MIN and abs(prev_dyaw) >= TURN_REV_MIN) else 0.0
    return rev + 0.2 * ((dyaw - prev_dyaw) / 40.0) ** 2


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
    # RARE_SHARE of the mean of the regions it has been in on that map), at most once per REVISIT_STEPS (or once
    # per match when once=True); stay is 1 while the last REGION_STAY_STEPS of this match were almost all in one.
    def __init__(self, once=False):
        self.once = bool(once)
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
        can_pay = (r not in self.paid) if self.once else (self.t - self.paid.get(r, -REVISIT_STEPS - 1) > REVISIT_STEPS)
        if r != self.cur and self.cur is not None and not first and self.rare(r) and can_pay:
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
                 name=None, warp_p=0.0, map_pose=True, region_once=False, medkit_search_w=0.0):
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
        self.regions = Regions(once=region_once)
        self.warp_p, self.wrng = warp_p, np.random.default_rng(rng_seed + 7919)
        self.map_pose, self.medkit_search_w = map_pose, float(medkit_search_w)
        self.osc_buf = deque(maxlen=OSC_BUF)
        self._reset_shaping()
        self.tap = None
        if live:
            from doomagent.dm.livetap import LiveTap
            self.tap = LiveTap(live, every_s=0.25, worker=name, cfg=cfg)

    def _reset_shaping(self, priv=None):
        """Command: reset per-life/per-match behavioral shaping trackers (and seed from priv if given)."""
        self.weak_weapon_steps = 0
        self.weapon_switch_cd, self.weapon_switch_paid = 0, 0
        self.min_med_dist = _nearest_item_dist(priv, HEALTH_ITEMS) if (priv is not None and priv.health < LOW_HP_THRESH) else None
        self.med_search_paid = 0.0
        self.chase_ttl, self.chase_steps = 0, 0
        self.chase_start_pos, self.last_enemy_pos = None, None
        self.chase_kill_window, self.chase_cooldown = 0, 0
        self.idle_ready_steps, self.rapid_streak = 0, 0
        self.no_enemy_steps, self.miss_shots = 0, 0
        self.last_shot_idle_ready = None
        self.osc_buf.clear()
        if priv is not None:
            self.osc_buf.append((priv.px, priv.py))
        self.prev_dyaw = None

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
        self._reset_shaping(self.env.privileged())
        self.stats = dict(variant=v.name, seed=seed, parts=np.zeros(N_PARTS, np.float64))
        return self._observe(obs, np.zeros(N_PARTS, np.float32) if parts is None else parts, done, match)

    def _update_chase_and_medkit(self, p, q, obs_first, frag, enemy_vis_p, epos_p, enemy_vis_q, parts):
        """Command: update chase and low-HP medkit-search parts after step p -> q."""
        if obs_first or q.deaths > p.deaths:
            self.chase_ttl, self.chase_steps = 0, 0
            self.chase_kill_window, self.chase_cooldown = 0, 0
        else:
            self.chase_cooldown = max(0, self.chase_cooldown - 1)
            if self.chase_kill_window > 0:
                if frag > 0.0:
                    parts[CHASE_KILL] = 1.0
                    self.chase_kill_window = 0
                else:
                    self.chase_kill_window -= 1
            # Start chase when enemy leaves sight without death or frag on this step.
            if enemy_vis_p and not enemy_vis_q and frag == 0.0 and q.deaths == p.deaths and epos_p is not None:
                self.chase_ttl, self.chase_steps = CHASE_TTL, 0
                self.last_enemy_pos, self.chase_start_pos = epos_p, (p.px, p.py)
            elif self.chase_ttl > 0:
                self.chase_steps += 1
                self.chase_ttl -= 1
                if enemy_vis_q:
                    moved = math.hypot(q.px - self.chase_start_pos[0], q.py - self.chase_start_pos[1])
                    d0 = math.hypot(self.last_enemy_pos[0] - self.chase_start_pos[0],
                                    self.last_enemy_pos[1] - self.chase_start_pos[1])
                    d1 = math.hypot(self.last_enemy_pos[0] - q.px, self.last_enemy_pos[1] - q.py)
                    if (self.chase_cooldown == 0 and self.chase_steps >= CHASE_MIN_STEPS
                            and moved >= CHASE_MIN_DIST and (d0 - d1) >= CHASE_MIN_DIST):
                        parts[CHASE_FIND] = 1.0
                        self.chase_kill_window = CHASE_KILL_WINDOW
                        self.chase_cooldown = CHASE_COOLDOWN
                    self.chase_ttl = 0
        if obs_first or q.health > p.health or q.health >= LOW_HP_THRESH:
            self.min_med_dist, self.med_search_paid = None, 0.0
            return
        cur_med = _nearest_item_dist(q, HEALTH_ITEMS)
        if cur_med is None:
            return
        if self.min_med_dist is None:
            self.min_med_dist = cur_med
            return
        if cur_med < self.min_med_dist:
            gain = self.min_med_dist - cur_med
            if self.medkit_search_w > 0.0:
                cap_rem = max(0.0, MEDKIT_SEARCH_CAP / self.medkit_search_w - self.med_search_paid)
                gain = min(gain, cap_rem)
            parts[MEDKIT_SEARCH] = gain
            self.med_search_paid += gain
            self.min_med_dist = cur_med

    def step(self, action):
        p = self.env.privileged()
        action = tuple(int(x) for x in action)
        if self.tap is not None:  # what the network plays (no teacher on the picture)
            self.tap(self.env, p, None, None, action, dict(seed=self.stats['seed'], step=self.t,
                                                          variant=self.stats['variant']))
        edist_p, epos_p = _nearest_visible_bot(p, self.cfg.width, self.cfg.min_vis_px)
        enemy_vis_p = edist_p is not None
        want_p = _want_weapon(p, edist_p)
        if p.weapon == want_p:
            self.weapon_switch_paid = 0
        if action[3] == 1:
            if p.weapon != want_p and self.weapon_switch_cd == 0 and self.weapon_switch_paid < WEAPON_SWITCH_MAX_PAID:
                sw_part = 1.0
                self.weapon_switch_paid += 1
            elif self.weapon_switch_cd > 0 or p.weapon == want_p:
                sw_part = -0.6
            else:
                sw_part = 0.0
            self.weapon_switch_cd = WEAPON_SWITCH_COOLDOWN
        else:
            sw_part = 0.0
            self.weapon_switch_cd = max(0, self.weapon_switch_cd - 1)
        strong_p = bool(p.owned) and p.weapon >= 3 and p.weapon == want_p
        self.weak_weapon_steps = (self.weak_weapon_steps + 1) if p.weapon != want_p else 0
        weak_part = float(self.weak_weapon_steps > WEAK_WEAPON_LAG)
        fired_ready = False
        if enemy_vis_p and p.attack_ready and p.ammo > 0:
            if action[2] == 1:
                self.last_shot_idle_ready = self.idle_ready_steps
                self.idle_ready_steps = 0
                fired_ready = True
            elif action[3] == 0:
                self.idle_ready_steps += 1
        else:
            self.idle_ready_steps = 0
        hesitate_part = float(enemy_vis_p and p.attack_ready and p.ammo > 0 and self.idle_ready_steps >= HESITATE_STEPS)
        if hesitate_part > 0.0:
            self.rapid_streak = 0
        if not enemy_vis_p:
            dyaw = TURN_DEG[action[1]]
            turn_part = _turn_smooth_penalty(dyaw, self.prev_dyaw)
            self.prev_dyaw = dyaw
        else:
            turn_part = 0.0
            self.prev_dyaw = None
        med_dist_p = _nearest_item_dist(p, MEDKIT_NORMAL) if (not enemy_vis_p and p.health >= HIGH_HP_THRESH) else None

        obs, r, done = self.env.step(action)
        q = self.env.privileged()
        parts = step_parts(p, q, obs.first, r)
        # fire pressed with no bot in sight (as the teacher sees them): shooting at nothing; the teacher never does
        parts[BLIND_FIRE] = float(action[2] == 1 and not enemy_vis_p)
        parts[WEAPON_SWITCH] = sw_part
        parts[WEAK_WEAPON] = 0.0 if obs.first else weak_part
        parts[HESITATE] = 0.0 if obs.first else hesitate_part
        parts[TURN_SMOOTH] = 0.0 if obs.first else turn_part

        edist_q, _ = _nearest_visible_bot(q, self.cfg.width, self.cfg.min_vis_px)
        enemy_vis_q = edist_q is not None
        if enemy_vis_q:
            self.no_enemy_steps = 0
        else:
            self.no_enemy_steps += 1
            if self.no_enemy_steps > RAPID_NO_ENEMY_RESET:
                self.rapid_streak = 0
        dmg = parts[2]
        if dmg > 0.0 and self.last_shot_idle_ready is not None and self.last_shot_idle_ready <= RAPID_IDLE_MAX:
            self.rapid_streak = min(self.rapid_streak + 1, RAPID_MAX_STREAK)
            parts[RAPID_HIT] = float(self.rapid_streak)
            self.miss_shots = 0
            self.last_shot_idle_ready = None
        elif fired_ready and dmg == 0.0:
            self.miss_shots += 1
            if self.miss_shots > RAPID_MAX_MISSES:
                self.rapid_streak = 0
        if r > 0.0 and self.rapid_streak > 0 and (self.last_shot_idle_ready is None
                                                  or self.last_shot_idle_ready <= RAPID_IDLE_MAX):
            parts[RAPID_KILL] = float(self.rapid_streak)
        if strong_p:
            if dmg > 0.0:
                parts[STRONG_HIT] = 1.0
            if r > 0.0:
                parts[STRONG_KILL] = float(r)

        self._update_chase_and_medkit(p, q, obs.first, r, enemy_vis_p, epos_p, enemy_vis_q, parts)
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
        med_dist_q = (_nearest_item_dist(q, MEDKIT_NORMAL)
                      if (not obs.first and not enemy_vis_q and med_dist_p is not None) else None)
        step_ctx = (enemy_vis_q, med_dist_p, med_dist_q)
        rec = self._observe(obs, parts, False, None, step_ctx=step_ctx)  # sets the stuck part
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

    def _observe(self, obs, parts, done, match, step_ctx=None):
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
            if obs.first:
                self._reset_shaping(p)
            elif step_ctx is not None:
                enemy_vis_q, med_dist_p, med_dist_q = step_ctx
                if (med_dist_p is not None and med_dist_q is not None and med_dist_q < MEDKIT_APPROACH_R
                        and med_dist_q < med_dist_p - MEDKIT_APPROACH_STEP
                        and parts[EXPLORE] == 0.0 and parts[REGION] == 0.0):
                    parts[MEDKIT_APPROACH] = 1.0
                if not enemy_vis_q and _oscillating(self.osc_buf, p.px, p.py):
                    parts[OSC] = 1.0
                self.osc_buf.append((p.px, p.py))
        else:
            self.regions.step(p.px, p.py, True)
            explore_step(self.visits, p.px, p.py, self.t)
        edist, _ = _nearest_visible_bot(p, c.width, c.min_vis_px)
        want_obs = _want_weapon(p, edist)
        if p.weapon == want_obs:
            self.weapon_switch_paid = 0
        need_weapon_switch = bool(p.owned and p.weapon != want_obs and self.weapon_switch_cd == 0)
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
            critic=critic_vec(p, mode, self.t, stuck, c, map_pose=self.map_pose), parts=parts, done=bool(done),
            match=match, need_weapon_switch=need_weapon_switch)

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


def worker(conn, cfg, variants, seeds, rng_seed, base_share, live=None, name=None, warp_p=0.0, map_pose=True,
           region_once=False, medkit_search_w=0.0):
    # a spawn process: ('start', None) or ('step', action) -> a record; ('close', None) ends it
    import os
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    try:
        import cv2
        cv2.setNumThreads(1)
    except Exception:
        pass
    import doomagent.env  # noqa: F401  the Windows timer fixes, before any game starts
    runner = Runner(cfg, variants, seeds, rng_seed, base_share, live=live, name=name, warp_p=warp_p,
                    map_pose=map_pose, region_once=region_once, medkit_search_w=medkit_search_w)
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
