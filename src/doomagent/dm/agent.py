import numpy as np
import torch

from doomagent.dm.config import DM
from doomagent.dm.model import gru_gates, load_model, net_from_state, split_logits


def sample_action_ids(logits_concat, temp: float, generator, only_move_turn: bool = True):
    """[Query] Sample (move, turn, fire, weapon) from concatenated head logits at temperature.

    Fire/weapon stay argmax when only_move_turn (external-review S2: noise only on move/turn,
    never on combat heads). Deterministic given the generator state."""
    parts = split_logits(logits_concat)
    out = []
    for i, lg in enumerate(parts):
        if temp <= 0.0 or (only_move_turn and i >= 2):
            out.append(int(lg.argmax()))
        else:
            probs = torch.softmax(lg.float().cpu() / float(temp), dim=0)  # CPU: generator is CPU-seeded
            out.append(int(torch.multinomial(probs, 1, generator=generator)))
    return tuple(out)


def pick_device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'


class DMAgent:
    # what an agent sees: the frame stack, [health, rockets] and whether a life just started
    def __init__(self, model, reset_every_step=False, num_loops=None, zero_plan=False,
                 reset_on_death=False, frozen_memory=False, freeze_hot=False, freeze_cold=False, zero_l1=False,
                 freeze_topdown=False, shuffle_slots=False, recall_once=False, zero_aimstrip=False,
                 plan_noise_std=0.0, collect_diag=False, z_anchor_pull=True, x0_reinject=0.0,
                 retract_target_rms=None, sample_temp=0.0, sample_all_heads=False,
                 branch_off=None, third_off=False, gates_off=True, escape=False, escape_thr=8,
                 stk_mode='v2_prox', route_off=False, zero_aim_res=False, zero_trk_res=False,
                 stay_latch_k=0, osc_latch_k=0):
        self.model, self.reset_every_step = model.eval(), reset_every_step
        self.stay_latch_k = int(stay_latch_k)
        self.osc_latch_k = int(osc_latch_k)
        self.num_loops, self.zero_plan = num_loops, zero_plan
        self.reset_on_death = reset_on_death
        for attr, val in (
            ('num_loops_eval', num_loops), ('zero_plan', zero_plan), ('frozen_memory', frozen_memory),
            ('freeze_hot', freeze_hot), ('freeze_cold', freeze_cold), ('zero_l1', zero_l1),
            ('freeze_topdown', freeze_topdown), ('shuffle_slots', shuffle_slots),
            ('recall_once', recall_once), ('zero_aimstrip', zero_aimstrip),
            ('plan_noise_std', float(plan_noise_std)), ('collect_diag', bool(collect_diag)),
            ('z_anchor_pull', bool(z_anchor_pull)), ('x0_reinject', float(x0_reinject)),
            ('retract_target_rms', retract_target_rms),
            ('branch_off', branch_off), ('third_off', bool(third_off)), ('gates_off', bool(gates_off)),
            ('stk_mode', stk_mode), ('route_off', bool(route_off)),
        ):
            if hasattr(model, attr):
                setattr(model, attr, val)
        if zero_aim_res and hasattr(model, 'aim_res'):
            with torch.no_grad():
                model.aim_res.weight.zero_(); model.aim_res.bias.zero_()
        if zero_trk_res and hasattr(model, 'trk_res'):
            with torch.no_grad():
                model.trk_res.weight.zero_(); model.trk_res.bias.zero_()
        self.sample_temp = float(sample_temp)
        self.sample_all_heads = bool(sample_all_heads)
        self.escape = bool(escape)
        self.escape_thr = int(escape_thr)
        self._esc_latched = False
        self._esc_hold = 0
        self._esc_fires = []
        self.esc_latch_count = 0   # K5: latch events this match
        self.esc_steps = 0         # K5: steps executed under escape substitution
        self._esc_rng = None
        self._stay_streak = 0
        self._osc_hist = []
        self._esc_source = None
        self._sample_gen = torch.Generator(device='cpu').manual_seed(777)
        self.dev = next(model.parameters()).device
        self.reset()

    @classmethod
    def from_path(cls, path, cfg=DM, **kw):
        dev = pick_device()
        return cls(load_model(path, cfg, map_location=dev).to(dev), **kw)

    def reset(self):
        self.h, self.since_reset = None, 0
        self._match_start = True
        self._prev_action = None
        self._sample_gen = torch.Generator(device='cpu').manual_seed(777)
        self._esc_latched = False
        self._esc_hold = 0
        self._esc_fires = []
        self.esc_latch_count = 0
        self.esc_steps = 0
        self._stay_streak = 0
        self._osc_hist = []
        self._esc_source = None
        self._esc_rng = np.random.default_rng(777)

    def escape_stats(self):
        return dict(latch_count=int(self.esc_latch_count), esc_steps=int(self.esc_steps))

    def _esc_update(self):
        # Latch logic shared by act()/explain() (Phase 0 parity): reads stk_cnt from prior state.
        if self.escape and self.h is not None and getattr(self.h, 'stk_cnt', None) is not None:
            _cnt = float(self.h.stk_cnt.detach().float().flatten()[0])
            if not self._esc_latched:
                if _cnt >= self.escape_thr and not any(a[2] > 0 for a in self._esc_fires[-16:]):
                    self._esc_latched = True
                    self._esc_source = 'stk'
                    self._esc_hold = 0
                    self.esc_latch_count += 1
            else:
                self._esc_hold += 1
                if (self._esc_source == 'stk' and _cnt == 0) or self._esc_hold >= 64:
                    self._esc_latched = False
                    self._esc_source = None
                    self._osc_hist = []

    def _stay_update(self, policy_act):
        # STAY-latch (Minimax No2): latch on policy STAY streak (no sensor), fire veto kept.
        self._stay_streak = self._stay_streak + 1 if int(policy_act[0]) == 0 else 0
        if not self.escape or not self.stay_latch_k:
            return
        if self._esc_latched and self._esc_source == 'stay' and self._stay_streak == 0:
            self._esc_latched = False
            self._esc_source = None
        if (not self._esc_latched and self._stay_streak >= self.stay_latch_k
                and not any(a[2] > 0 for a in self._esc_fires[-16:])):
            self._esc_latched = True
            self._esc_source = 'stay'
            self._esc_hold = 0
            self.esc_latch_count += 1

    def _osc_update(self, policy_act):
        # Strafe-oscillation latch: K policy steps of lateral-only strafing (no turn, both sides).
        # Catches the 80010 cliff where stay/stk triggers never fire and continuous fire vetoes them.
        if not self.escape or not self.osc_latch_k:
            return
        mv, tn = int(policy_act[0]), int(policy_act[1])
        if mv in (3, 4) and tn == 0:
            self._osc_hist.append(mv)
            if len(self._osc_hist) > self.osc_latch_k:
                self._osc_hist.pop(0)
        else:
            self._osc_hist = []
            if self._esc_latched and self._esc_source == 'osc':
                self._esc_latched = False
                self._esc_source = None
        if (not self._esc_latched and len(self._osc_hist) >= self.osc_latch_k
                and 3 in self._osc_hist and 4 in self._osc_hist):
            self._esc_latched = True
            self._esc_source = 'osc'
            self._esc_hold = 0
            self.esc_latch_count += 1

    def _esc_apply(self, act):
        if self.escape and self._esc_latched:
            act = (int(self._esc_rng.choice([1, 2, 3, 4, 5, 6])), act[1], act[2], act[3])
            self.esc_steps += 1
        if self.escape:
            self._esc_fires.append(act)
            if len(self._esc_fires) > 16:
                self._esc_fires = self._esc_fires[-16:]
        return act

    @torch.no_grad()
    def _step(self, frames, vec, first):
        n = int(self.reset_every_step)  # True: every step; N: the memory is emptied after every N steps
        is_fastloop = getattr(self.model, 'arch', 'dmnet') == 'fastloop'
        is_cl = getattr(self.model, 'arch', 'dmnet') == 'corticalloop'
        is_episodic = is_fastloop or is_cl
        if (not is_episodic and first) or (n and self.since_reset >= n):
            self.h, self.since_reset = None, 0  # a new life starts with an empty memory
            self._match_start = True
            self._prev_action = None
        if is_episodic and self.reset_on_death and first:
            self.h = None  # ablation: W_t -> W0 at every death
            self._match_start = True
            self._prev_action = None
        if first:  # Phase 0: escape latch must not leak across respawns within a match
            self._esc_latched = False
            self._esc_hold = 0
            self._esc_fires = []
            self._stay_streak = 0
            self._osc_hist = []
            self._esc_source = None
        self.since_reset += 1
        f = torch.from_numpy(np.ascontiguousarray(frames))[None, None].to(self.dev)
        v = torch.as_tensor(np.asarray(vec, np.float32))[None, None].to(self.dev)
        m = self.model
        if is_cl:
            first_t = torch.tensor([[bool(first)]], device=self.dev)
            mfirst_t = torch.tensor([[bool(self._match_start or self.h is None)]], device=self.dev)
            h_s1, p_pre, h_out, _, _, trk_dm, trk_dt, _aux = m.encode_trunk(
                f, v, self.h, prev_actions=self._prev_action,
                first=first_t, match_first=mfirst_t,
            )
            logits = m.decode_logits(h_s1, p_pre=p_pre, zero_plan=self.zero_plan,
                                     trk_dmove=trk_dm, trk_dturn=trk_dt)[0, 0].float()
            self._match_start = False
            self.h = h_out
            return logits, h_s1[0, 0], h_s1, None, None
        if is_fastloop:
            first_t = torch.tensor([[bool(first)]], device=self.dev)
            mfirst_t = torch.tensor([[bool(self._match_start or self.h is None)]], device=self.dev)
            with torch.amp.autocast(device_type=self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == 'cuda'):
                z_out, h_out = m.trunk(f, v, self.h, first=first_t, match_first=mfirst_t, prev_actions=self._prev_action)
                logits = m.policy_logits(z_out)[0, 0].float()
            self._match_start = False
            self.h = h_out
            return logits, z_out[0, 0, :m.hidden], z_out, None, None
        feat, hid, h_out = m.features(f, v, self.h)
        z = None
        if m.memory:
            prev = self.h[0] if self.h is not None else torch.zeros(1, m.gru.state_size, device=self.dev)
            if m.rnn_kind == 'gru':  # the update gate of the original core, for the memory views
                _, z, _, _ = gru_gates(m.gru, m.rnn_in(feat[:, 0], v[:, 0]), prev)
            logits = m.head(hid)[0, 0]
        else:
            prev = None
            logits = m.head(torch.cat([feat, v], -1))[0, 0]
        self.h = h_out
        return logits, feat[0, 0], hid, z, prev

    def act(self, frames, vec, first):
        # (move, turn, fire, weapon): argmax by default; with sample_temp>0, move/turn are
        # sampled at that temperature (seeded generator, reseeded per match in reset) while
        # fire/weapon stay argmax unless sample_all_heads (external-review S2 screen).
        # Escape (E2 onboard): deterministic seeded MOVE replacement while the model's own
        # stuck counter (stk_cnt from previous step state) is latched — substituted move is
        # what gets written to _prev_action, so counter/memory see the executed action.
        self._esc_update()
        lg = self._step(frames, vec, first)[0]
        if getattr(self, 'sample_temp', 0.0) and float(self.sample_temp) > 0.0:
            act = sample_action_ids(lg, float(self.sample_temp), self._sample_gen,
                                    only_move_turn=not getattr(self, 'sample_all_heads', False))
        else:
            act = tuple(int(x.argmax()) for x in split_logits(lg))
        self._stay_update(act)
        self._osc_update(act)
        act = self._esc_apply(act)
        if getattr(self.model, 'arch', 'dmnet') in ('fastloop', 'corticalloop'):
            self._prev_action = torch.tensor([[act]], device=self.dev, dtype=torch.long)
        return act

    def explain(self, frames, vec, first):
        self._esc_update()  # Phase 0: trace mode must test the same policy as act()
        logits, feat, hid, z, prev = self._step(frames, vec, first)
        probs = [torch.softmax(lg, 0).cpu().numpy() for lg in split_logits(logits)]
        act = tuple(int(p.argmax()) for p in probs)
        self._stay_update(act)
        self._osc_update(act)
        act = self._esc_apply(act)
        if getattr(self.model, 'arch', 'dmnet') in ('fastloop', 'corticalloop'):
            self._prev_action = torch.tensor([[act]], device=self.dev, dtype=torch.long)
        cpu = lambda t: None if t is None else t.reshape(-1).cpu().numpy()  # noqa: E731
        return dict(action=act, probs=probs, feat=cpu(feat), h=cpu(hid),
                    h_prev=cpu(prev), z=cpu(z))


class DMChooser:
    # a picklable chooser(obs, priv) for worker processes: the weights travel, the model is built in
    # the worker on first use; reads obs.frames, obs.vec and obs.first only
    def __init__(self, state, memory, cfg=DM, reset_every_step=False, keep_trace=False,
                 num_loops=None, zero_plan=False, reset_on_death=False, frozen_memory=False, keep_diag=False,
                 freeze_hot=False, freeze_cold=False, zero_l1=False, freeze_topdown=False, shuffle_slots=False,
                 recall_once=False, zero_aimstrip=False, plan_noise_std=0.0, z_anchor_pull=True,
                 x0_reinject=0.0, retract_target_rms=None, sample_temp=0.0, sample_all_heads=False,
                 branch_off=None, third_off=False, gates_off=True, escape=False, escape_thr=8,
                 stk_mode='v2_prox', route_off=False, zero_aim_res=False, zero_trk_res=False,
                 stay_latch_k=0, osc_latch_k=0, weapon_rule=False, oracle=None):
        self.stay_latch_k, self.weapon_rule, self.oracle = int(stay_latch_k), bool(weapon_rule), oracle
        self.osc_latch_k = int(osc_latch_k)
        self.teacher = None
        self.stk_mode, self.route_off = stk_mode, bool(route_off)
        self.zero_aim_res, self.zero_trk_res = bool(zero_aim_res), bool(zero_trk_res)
        self.state = {k: v.detach().cpu() for k, v in state.items()}
        self.escape = bool(escape)
        self.escape_thr = int(escape_thr)
        self.memory, self.cfg, self.reset_every_step, self.keep_trace = memory, cfg, reset_every_step, keep_trace
        self.branch_off, self.third_off, self.gates_off = branch_off, bool(third_off), bool(gates_off)
        self.z_anchor_pull, self.x0_reinject = bool(z_anchor_pull), float(x0_reinject)
        self.retract_target_rms = retract_target_rms
        self.sample_temp, self.sample_all_heads = float(sample_temp), bool(sample_all_heads)
        self.num_loops, self.zero_plan = num_loops, zero_plan
        self.reset_on_death, self.frozen_memory, self.keep_diag = reset_on_death, frozen_memory, keep_diag
        self.freeze_hot, self.freeze_cold, self.zero_l1 = freeze_hot, freeze_cold, zero_l1
        self.freeze_topdown, self.shuffle_slots = freeze_topdown, shuffle_slots
        self.recall_once, self.zero_aimstrip = recall_once, zero_aimstrip
        self.plan_noise_std = float(plan_noise_std)
        self.agent, self.steps, self._feat, self._h, self._diag = None, 0, [], [], []
        self._blind_walls, self._blind_sid, self._blind_t, self._blind_side = None, None, 0, 1

    def __getstate__(self):
        return dict(self.__dict__, agent=None, teacher=None)

    def reset(self):
        if self.agent is not None:
            self.agent.reset()
        if self.teacher is not None:
            self.teacher.reset()
        self.steps, self._diag = 0, []
        self._blind_walls, self._blind_sid, self._blind_t, self._blind_side = None, None, 0, 1

    def _blind_action(self, priv, student_act):
        """Handcrafted local explorer (no global map / hidden items): wall-avoiding forward
        + turn to visible items + periodic sweep. Used only to estimate imitable search ceiling."""
        import math
        from doomagent.dm.actions import TURN_DEG
        from doomagent.dm.config import ITEM_KIND
        from doomagent.dm.nav import walls_from_sectors
        from doomagent.dm.proximity import raycast_depths
        if self._blind_walls is None or self._blind_sid != id(priv.sectors):
            self._blind_walls = walls_from_sectors(priv.sectors)
            self._blind_sid = id(priv.sectors)
            self._blind_t = 0
            self._blind_side = 1
        self._blind_t += 1
        d = raycast_depths(self._blind_walls, float(priv.px), float(priv.py), float(priv.angle))
        center = float(min(d[6:10]))
        left = float(sum(d[2:6]) / 4.0)
        right = float(sum(d[10:14]) / 4.0)
        turn_arr = list(TURN_DEG)

        def turn_toward(err_deg):
            err_deg = (err_deg + 180.0) % 360.0 - 180.0
            if abs(err_deg) < 1.0:
                return 0
            idx = int(min(range(len(turn_arr)), key=lambda i: abs(turn_arr[i] - err_deg)))
            return idx if turn_arr[idx] != 0 else 0

        items = [l for l in priv.labels
                 if l.object_name in ITEM_KIND and priv.vis_px.get(int(l.object_id), 0) > 0]
        if items:
            l = min(items, key=lambda l: math.hypot(l.x - priv.px, l.y - priv.py))
            want = math.degrees(math.atan2(l.y - priv.py, l.x - priv.px))
            err = (want - priv.angle + 180.0) % 360.0 - 180.0
            ti = turn_toward(err) if abs(err) > 5.5 else 0
            mv = 1 if (abs(err) < 25.0 and center > 48.0) else 0
            return (mv, ti, 0, student_act[3])
        side = 1 if left > right * 1.15 else (-1 if right > left * 1.15 else self._blind_side)
        if center < 72.0:
            if (side > 0 and left < 48.0) or (side < 0 and right < 48.0):
                side = -side
                self._blind_side = side
            ang = 30.0 if center > 32.0 else 40.0
            return (0, turn_toward(ang * side), 0, student_act[3])
        ti = 0
        if self._blind_t % 96 == 0:
            self._blind_side = -self._blind_side
        if self._blind_t % 10 == 0 and abs(left - right) > 0.25 * max(left, right):
            ti = turn_toward(5.0 if left > right else -5.0)
        return (1, ti, student_act[2], student_act[3])

    def __call__(self, obs, priv):
        if self.agent is None:
            dev = pick_device()
            m = net_from_state(self.state, self.cfg, self.memory)
            _missing = [k for k in m.state_dict() if k not in self.state]
            _st = self.state
            _fsp = 'loop.fuse_state_proj.weight'
            if 'loop.stk_eps' in m.state_dict() and 'loop.stk_eps' not in _st:
                _st = {**_st, 'loop.stk_eps': torch.tensor(0.70)}  # v2_prox scale (was 0.05 v1 shim)
            if _fsp in _st and _st[_fsp].shape[1] < m.state_dict()[_fsp].shape[1]:
                _w = torch.zeros(m.state_dict()[_fsp].shape, dtype=_st[_fsp].dtype)
                _w[:, :_st[_fsp].shape[1]] = _st[_fsp]
                _st = {**_st, _fsp: _w}  # stuck-counter column starts inert (zero)
            if _missing and all(k.startswith('trk_') or k.startswith('aim_res.') or k.startswith('route_')
                                for k in _missing):
                m.load_state_dict(_st, strict=False)
            else:
                m.load_state_dict(_st)
            self.agent = DMAgent(m.to(dev), self.reset_every_step, num_loops=self.num_loops, zero_plan=self.zero_plan,
                                 reset_on_death=self.reset_on_death, frozen_memory=self.frozen_memory,
                                 freeze_hot=self.freeze_hot, freeze_cold=self.freeze_cold, zero_l1=self.zero_l1,
                                 freeze_topdown=self.freeze_topdown, shuffle_slots=self.shuffle_slots,
                                 recall_once=self.recall_once, zero_aimstrip=self.zero_aimstrip,
                                 plan_noise_std=self.plan_noise_std, collect_diag=self.keep_diag,
                                 z_anchor_pull=self.z_anchor_pull, x0_reinject=self.x0_reinject,
                                 retract_target_rms=self.retract_target_rms,
                                 sample_temp=self.sample_temp, sample_all_heads=self.sample_all_heads,
                                 branch_off=self.branch_off, third_off=self.third_off, gates_off=self.gates_off,
                                 escape=self.escape, escape_thr=self.escape_thr,
                                 stk_mode=self.stk_mode, route_off=self.route_off,
                                 zero_aim_res=self.zero_aim_res, zero_trk_res=self.zero_trk_res,
                                 stay_latch_k=self.stay_latch_k, osc_latch_k=self.osc_latch_k)
        self.steps += 1
        if not self.keep_trace:
            act = self.agent.act(obs.frames, obs.vec, obs.first)
        else:
            info = self.agent.explain(obs.frames, obs.vec, obs.first)
            self._feat.append(info['feat'].astype(np.float16))
            if info['h'] is not None:
                self._h.append(info['h'].astype(np.float16))
            act = info['action']
        if self.weapon_rule and priv is not None and int(getattr(priv, 'weapon', -1)) == 2 and act[3] == 0:
            # No1 oracle arm at chooser level (priv available here): pistol in hand, better usable -> switch
            import math as _math
            from doomagent.dm.weapons import best_weapon as _bw
            _vis = [l for l in priv.labels if l.object_name == 'DoomPlayer' and priv.vis_px.get(l.object_id, 0) > 0]
            _dist = min((_math.hypot(l.x - priv.px, l.y - priv.py) for l in _vis), default=999.0)
            _best = _bw(priv.owned, priv.slot_ammo, _dist)
            if _best is not None and int(_best) != 2:
                act = (act[0], act[1], act[2], 1)
                if getattr(self.agent, '_prev_action', None) is not None:
                    self.agent._prev_action[0, 0, 3] = 1
        if self.oracle and priv is not None:
            from doomagent.dm.teacher import DMTeacher, visible_bots
            if self.teacher is None:
                self.teacher = DMTeacher(self.cfg)
            t_act = tuple(int(x) for x in self.teacher(obs, priv))
            bots = visible_bots(priv.labels, priv.px, priv.py, self.cfg.width, priv.vis_px, self.cfg.min_vis_px)
            enemy = bool(bots)
            if self.oracle == 'nav':
                # Arm A: teacher controls when NO enemy visible; fully student otherwise
                if not enemy:
                    act = t_act
            elif self.oracle == 'combat':
                # Arm B: when enemy visible: move=student, turn/fire/weapon=teacher
                if enemy:
                    act = (act[0], t_act[1], t_act[2], t_act[3])
            elif self.oracle == 'fire':
                # Arm C: only fire=teacher when enemy visible (diagnostic only: invalid mix)
                if enemy:
                    act = (act[0], act[1], t_act[2], act[3])
            elif self.oracle == 'weapon':
                # decomposition: teacher weapon head only (student move/turn/fire), all steps
                act = (act[0], act[1], act[2], t_act[3])
            elif self.oracle == 'weapon_nav':
                # pure Arm-A decomposition: teacher weapon only outside combat
                if not enemy:
                    act = (act[0], act[1], act[2], t_act[3])
            elif self.oracle == 'nav_noweapon':
                # decomposition: teacher move+turn outside combat only; student fire/weapon
                if not enemy:
                    act = (t_act[0], t_act[1], act[2], act[3])
            elif self.oracle == 'combat_noweapon':
                # decomposition: teacher turn+fire when enemy visible; student move/weapon
                if enemy:
                    act = (act[0], t_act[1], t_act[2], act[3])
            elif self.oracle == 'search':
                # teacher full act in search/loot/gear modes (patrol/gear/items), else student
                if self.teacher.mode in ('patrol', 'gear', 'items'):
                    act = t_act
            elif self.oracle == 'chase':
                # teacher full act only in chase mode (approaching last seen), else student
                if self.teacher.mode == 'chase':
                    act = t_act
            elif self.oracle == 'blind_nav':
                # handcrafted local explorer when no visible enemy; student in combat
                if not enemy:
                    act = self._blind_action(priv, act)
            if getattr(self.agent, '_prev_action', None) is not None:
                self.agent._prev_action[0, 0, 0] = act[0]
                self.agent._prev_action[0, 0, 1] = act[1]
                self.agent._prev_action[0, 0, 2] = act[2]
                self.agent._prev_action[0, 0, 3] = act[3]
        if self.keep_diag:
            self._diag.append({k: float(v) for k, v in getattr(self.agent.model, 'last_diag', {}).items()
                               if isinstance(v, float)})
        return act

    def escape_stats(self):
        return self.agent.escape_stats() if self.agent is not None else dict(latch_count=0, esc_steps=0)

    def take_trace(self):
        dim = len(self._feat[0]) if self._feat else int(getattr(getattr(self.agent, 'model', None), 'hidden', 512))
        out = dict(feat=np.array(self._feat, np.float16).reshape(-1, dim),
                   h=(np.array(self._h, np.float16).reshape(len(self._h), -1) if self._h
                      else np.zeros((0, dim), np.float16)) if self.memory else None)
        self._feat, self._h = [], []
        return out

    def take_diag(self):
        out = {k: np.asarray([d[k] for d in self._diag], np.float32) for k in (self._diag[0] if self._diag else {})}
        self._diag = []
        return out


def agent_chooser(agent):
    class Chooser:
        def reset(self):
            agent.reset()

        def __call__(self, obs, priv):
            return agent.act(obs.frames, obs.vec, obs.first)

    return Chooser()
