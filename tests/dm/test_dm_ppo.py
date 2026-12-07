import math
from collections import deque
from dataclasses import replace

import numpy as np
import pytest
import torch

from dmfiles import FakeMatchEnv, StubTeacher, row  # tests/dm is on sys.path
from doomagent.dm.actions import FORWARD, VEC_DIM
from doomagent.dm.agent import DMAgent
from doomagent.dm.config import DM
from doomagent.dm.env import DMPrivileged
from doomagent.dm.evaluate import stuck_steps
from doomagent.dm.model import DMNet, split_logits
from doomagent.dm.ppo import (REWARD, Collector, Critic, PPOCfg, gae, local_envs, prior_kl, schedule,
                              stack_index, update)
from doomagent.dm.rlenv import (CELL, LINGER_STEPS, N_PARTS, PARTS, PRIV_DIM, REGION_SIZE, REGION_STAY_STEPS,
                                REVISIT_STEPS, Regions, Runner, critic_vec, explore_step, step_parts, stuck_now)
from doomagent.variants import BASE


def test_features_seq_zeroes_the_memory_at_life_starts_like_step_by_step():
    torch.manual_seed(0)
    m = DMNet(DM, memory=True).eval()
    B, T = 2, 5
    frames = torch.randint(0, 255, (B, T, DM.stack, DM.height, DM.width), dtype=torch.uint8)
    vec, h0 = torch.rand(B, T, VEC_DIM), torch.randn(1, B, 512)
    first = torch.zeros(B, T, dtype=torch.bool)
    first[0, 3] = first[1, 0] = True
    with torch.no_grad():
        z, h = m.trunk(frames, vec, h0, first)
        hh, outs = h0.clone(), []
        for t in range(T):
            zt, hh = m.trunk(frames[:, t:t + 1], vec[:, t:t + 1], hh * (~first[:, t]).float()[None, :, None])
            outs.append(zt)
    assert torch.allclose(z, torch.cat(outs, 1), atol=1e-5) and torch.allclose(h, hh, atol=1e-5)


def test_policy_logits_equal_the_agent_that_plays_evaluations():
    torch.manual_seed(1)
    m = DMNet(DM, memory=True).eval()
    T = 4
    frames = torch.randint(0, 255, (1, T, DM.stack, DM.height, DM.width), dtype=torch.uint8)
    vec = torch.rand(1, T, VEC_DIM)
    first = torch.tensor([[True, False, True, False]])
    agent = DMAgent(m)
    with torch.no_grad():
        logits = m.head(m.trunk(frames, vec, None, first)[0])[0]
        for t in range(T):
            want = tuple(int(lg.argmax()) for lg in split_logits(logits[t]))
            assert agent.act(frames[0, t].numpy(), vec[0, t].numpy(), bool(first[0, t])) == want


def test_gae_does_not_carry_value_across_a_match_end():
    adv, ret = gae(torch.tensor([[1.0, 0.0, 2.0]]), torch.tensor([[0.5, 0.4, 0.3]]), torch.tensor([[0.0, 1.0, 0.0]]),
                   torch.tensor([1.0]), 0.9, 0.8)
    assert torch.allclose(adv, torch.tensor([[0.572, -0.4, 2.6]])) and torch.allclose(ret, adv + torch.tensor([[0.5, 0.4, 0.3]]))


def test_stack_index_follows_the_dmobs_rule_across_the_rollout_start():
    S, T = DM.stack, 9
    first = np.zeros(T, bool)
    first[[2, 3]] = True
    stack = deque([-3, -2, -1, 0], maxlen=S)  # frame ids; the stack of step 0 came from the rollout before
    buf, want = list(stack), []
    for t in range(T):
        if t:
            if first[t]:
                stack.extend([t] * S)
            else:
                stack.append(t)
            buf.append(t)
        want.append(list(stack))
    got = np.array(buf)[stack_index(first, S)]
    assert (got == np.array(want)).all()


def priv(**kw):
    base = dict(frags=0.0, deaths=0.0, damage=0.0, health=100.0, armor=0.0, ammo=20.0, weapon=2,
                owned=(0, 1, 1, 0, 0, 0, 0, 0), player_frags=(0.0,) * 8)
    return DMPrivileged(**dict(base, **kw))


def test_step_parts():
    p = priv()
    assert step_parts(p, priv(frags=1.0, damage=40.0), False, 1.0).tolist() == [1, 0, 40] + [0] * (N_PARTS - 3)
    assert step_parts(p, priv(health=125.0), False, 0.0)[PARTS.index('item')] == 1
    assert step_parts(p, priv(health=125.0, deaths=1.0), True, 0.0)[[1, 3]].tolist() == [1, 0]  # a respawn: no pickup
    got = step_parts(p, priv(weapon=4, owned=(0, 1, 1, 0, 1, 0, 0, 0), ammo=40.0), False, 0.0)
    assert got[PARTS.index('weapon')] == 1 and got[PARTS.index('item')] == 0  # a switch is not an ammo pickup
    assert step_parts(p, priv(frags=-1.0), False, -1.0)[0] == -1


def test_stuck_now_counts_the_steps_the_evaluator_counts():
    rng = np.random.default_rng(0)
    T = 400
    pos = np.cumsum(rng.choice([0.0, 0.5, 6.0], size=(T, 2), p=[0.5, 0.3, 0.2]), 0)
    enemy, first = rng.random(T) < 0.03, rng.random(T) < 0.01
    hist, n = deque(maxlen=18), 0
    for t in range(T):
        hist.append((pos[t, 0], pos[t, 1], bool(enemy[t] or first[t])))
        n += stuck_now(hist)
    assert n == stuck_steps([tuple(x) for x in pos], list(enemy), list(first)) > 0


def test_explore_rewards_a_cell_left_long_ago_and_not_staying_in_it():
    visits = {}
    assert explore_step(visits, 10.0, 10.0, 0) == 1.0
    assert explore_step(visits, 20.0, 10.0, 1) == 0.0  # the same cell
    assert explore_step(visits, CELL + 1.0, 10.0, 2) == 1.0
    assert explore_step(visits, 10.0, 10.0, 3) == 0.0  # back after 3 steps
    assert explore_step(visits, 10.0, 10.0, 3 + REVISIT_STEPS + 1) == 1.0  # back after 30 s


def test_runner_explore_and_linger_parts():
    # 60 steps in one spot (lingering after 5 s, stuck after 2 s), then a run east through new cells
    rows = [row(px=0.0 if t < 60 else 200.0 * (t - 59), first=t == 0) for t in range(80)]
    r = Runner(DM, [BASE], (7,), 0, env_factory=lambda cfg, v: FakeMatchEnv(rows), teacher=StubTeacher((0, 0, 0, 0)))
    r.start()
    parts = np.stack([r.step((0, 0, 0, 0))['parts'] for _ in range(79)])
    lin, exp, stk = (parts[:, PARTS.index(k)] for k in ('linger', 'explore', 'stuck'))
    assert lin[:LINGER_STEPS - 1].sum() == 0 and lin[LINGER_STEPS - 1:59].all() and not lin[60:].any()
    assert stk[16:59].all() and exp[:59].sum() == 0 and exp[59:].all()


def test_territory_counts_holding_a_patch_even_with_bots_in_sight():
    # 150 steps strafing within 100 units with a bot always in sight, then a long run east
    rows = [row(px=50.0 * (t % 3) if t < 150 else 300.0 * (t - 149), bot=True, first=t == 0) for t in range(180)]
    r = Runner(DM, [BASE], (7,), 0, env_factory=lambda cfg, v: FakeMatchEnv(rows), teacher=StubTeacher((0, 0, 0, 0)))
    r.start()
    parts = np.stack([r.step((0, 0, 0, 0))['parts'] for _ in range(179)])
    ter, lin = parts[:, PARTS.index('territory')], parts[:, PARTS.index('linger')]
    assert not ter[:87].any() and ter[87:149].all() and not ter[155:].any() and not lin.any()


def test_blind_fire_is_fire_with_no_bot_in_sight():
    rows = [row(bot=t >= 5, first=t == 0) for t in range(12)]
    r = Runner(DM, [BASE], (7,), 0, env_factory=lambda cfg, v: FakeMatchEnv(rows), teacher=StubTeacher((0, 0, 0, 0)))
    r.start()
    blind = [r.step((0, 0, 1, 0))['parts'][PARTS.index('blind_fire')] for _ in range(10)]
    assert blind[:5] == [1.0] * 5 and not any(blind[5:])


def test_regions_pay_for_entering_a_rare_region_once_per_30_s_and_flag_holding_one():
    g = Regions()
    assert g.step(10, 10, True) == (0.0, 0.0)  # a life start: no reward
    for _ in range(99):
        g.step(20, 20, False)
    assert g.step(REGION_SIZE + 10, 10, False)[0] == 1.0  # a region never visited
    assert g.step(10, 10, False)[0] == 0.0  # home is not rare
    assert g.step(REGION_SIZE + 10, 10, False)[0] == 0.0  # paid already within 30 s
    g.reset()  # a new match: the counts stay, so the region keeps paying until it is visited often
    g.step(10, 10, True)
    assert g.step(REGION_SIZE + 10, 10, False)[0] == 1.0
    for _ in range(200):
        g.step(REGION_SIZE + 10, 10, False)
    g.step(10, 10, False)
    g.t += REVISIT_STEPS + 1
    assert g.step(REGION_SIZE + 10, 10, False)[0] == 0.0  # visited as much as home now: not rare
    g.reset()
    stays = [g.step(10, 10, i == 0)[1] for i in range(REGION_STAY_STEPS + 5)]
    assert not any(stays[:REGION_STAY_STEPS - 1]) and all(stays[REGION_STAY_STEPS - 1:])


class WarpEnv(FakeMatchEnv):
    sectors = [(0.0, 64.0, ((0.0, 0.0, 512.0, 0.0, True), (512.0, 0.0, 512.0, 512.0, True),
                            (512.0, 512.0, 0.0, 512.0, True), (0.0, 512.0, 0.0, 0.0, True)))]

    def __init__(self, rows):
        super().__init__(rows)
        self.warps = []

    def teleport(self, x, y):
        self.warps.append((x, y))
        return self._obs()


def test_runner_warps_at_match_and_life_starts_with_its_chance():
    rows = [row(first=t in (0, 10, 20), deaths=float(t >= 10) + float(t >= 20)) for t in range(30)]
    env = WarpEnv(rows)
    r = Runner(DM, [BASE], (7,), 0, env_factory=lambda cfg, v: env, teacher=StubTeacher((0, 0, 0, 0)), warp_p=1.0)
    r.start()
    [r.step((0, 0, 0, 0)) for _ in range(25)]
    assert len(env.warps) == 3 and all(0 < x < 512 and 0 < y < 512 for x, y in env.warps)
    env2 = WarpEnv(rows)
    r2 = Runner(DM, [BASE], (7,), 0, env_factory=lambda cfg, v: env2, teacher=StubTeacher((0, 0, 0, 0)))
    r2.start()
    [r2.step((0, 0, 0, 0)) for _ in range(25)]
    assert env2.warps == []


def test_critic_vec():
    v = critic_vec(priv(frags=3.0, player_frags=(3.0, 5.0) + (0.0,) * 6), 'chase', 525, True)
    assert v.shape == (PRIV_DIM,) and np.isfinite(v).all() and v[0] == 0.5 and v[3] == pytest.approx(-0.2)


def fake_rows(T=40):
    # a death at step 10 (frag before it), one more frag at 20, the match ends at T
    return [row(px=float(t), first=t in (0, 10), deaths=float(t >= 10), frags=float(t >= 5) + float(t >= 20))
            for t in range(T)]


def test_runner_records_and_match_numbers():
    r = Runner(DM, [BASE], (7,), 0, env_factory=lambda cfg, v: FakeMatchEnv(fake_rows()),
               teacher=StubTeacher((FORWARD, 0, 1, 0)))
    rec = r.start()
    assert rec['first'] and rec['frame'].shape == (DM.height, DM.width) and tuple(rec['label']) == (FORWARD, 0, 1, 0)
    assert rec['critic'].shape == (PRIV_DIM,) and not rec['map_ok'] and not rec['depth_ok']
    recs = [r.step((0, 0, 0, 0)) for _ in range(40)]
    end = recs[-1]
    assert end['done'] and end['first'] and end['match']['frags'] == 2.0 and end['match']['length'] == 40
    assert end['match']['parts']['frag'] == 2.0 and end['match']['parts']['death'] == 1.0
    assert sum(x['done'] for x in recs) == 1 and recs[9]['first']


def test_collect_and_update_train_the_policy_and_frozen_trains_the_critic_only():
    torch.manual_seed(0)
    cfg = replace(DM, seg_len=8)
    envs = local_envs(2, cfg, [BASE], (7,), env_factory=lambda c, v: FakeMatchEnv(fake_rows(30)),
                      teacher_factory=lambda: StubTeacher((FORWARD, 0, 1, 0)))
    model = DMNet(cfg, memory=True, aux=True, spatial=True)
    critic = Critic(model.head.in_features)
    pc = replace(PPOCfg(), horizon=16, mb_windows=2, epochs=1, lr=1e-3)
    col = Collector(envs, 2, cfg, 'cpu', True)
    roll = col.collect(model, critic, pc.horizon, REWARD)
    assert roll['fbuf'].shape[:2] == (2, cfg.stack - 1 + 16) and roll['h0'].shape == (2, 2, 512)
    assert roll['parts'].shape == (2, 16, N_PARTS) and np.isfinite(roll['reward']).all()
    opt_a, opt_c = torch.optim.Adam(model.parameters(), 1e-3), torch.optim.Adam(critic.parameters(), 1e-3)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    out = update(model, critic, opt_a, opt_c, roll, pc, 1.0, frozen=True, cfg=cfg)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items()) and math.isfinite(out['v_loss'])
    roll = col.collect(model, critic, pc.horizon, REWARD)
    assert len(col.matches) == 2 and col.matches[0]['frags'] == 2.0
    prior = DMNet(cfg, memory=True, aux=True, spatial=True).eval()
    out = update(model, critic, opt_a, opt_c, roll, pc, 1.0, frozen=False, cfg=cfg, prior=prior, prior_w=0.1)
    assert not torch.equal(before['head.weight'], model.state_dict()['head.weight'])
    assert all(math.isfinite(out[k]) for k in ('pg', 'ks', 'aux', 'spatial', 'kl', 'agree_move', 'prior_kl'))


def test_v6_collect_snapshots_the_full_memory_state_at_every_window():
    from doomagent.dm.fastloop_v6 import FastLoopNetV6
    torch.manual_seed(0)
    cfg = replace(DM, seg_len=8)
    envs = local_envs(2, cfg, [BASE], (7,), env_factory=lambda c, v: FakeMatchEnv(fake_rows(30)),
                      teacher_factory=lambda: StubTeacher((FORWARD, 0, 1, 0)))
    model = FastLoopNetV6(cfg, aux=True, spatial=True)
    critic = Critic(model.z_dim)
    pc = replace(PPOCfg(), horizon=16, mb_windows=2, epochs=1, lr=1e-3)
    col = Collector(envs, 2, cfg, 'cpu', True)
    roll = col.collect(model, critic, pc.horizon, REWARD)
    assert roll['h0'].shape == (2, 2, model.state_size)
    init = model.init_state(2, 'cpu')[0]
    assert torch.equal(roll['h0'][:, 0], init)  # the collector starts from the model's init state
    assert not torch.equal(roll['h0'][:, 1], init)  # the second window carries the whole v6 state
    _, buf, w_hot, _, _, _, cnt = model._unpack_state(roll['h0'][:, 1][None], 2, 'cpu')
    assert buf.abs().sum() > 0 and cnt.sum() > 0
    assert not torch.equal(w_hot, model.mem.W0_hot.expand(2, -1, -1))


def test_update_mixes_in_the_teachers_demonstrations(tmp_path):
    from dmfiles import make_match
    from doomagent.dm.ppo import demo_batches
    torch.manual_seed(0)
    cfg = replace(DM, seg_len=8, burn_in=2)
    for s in range(2):
        make_match(tmp_path / 'demo', s, T=40, aux=True)
    envs = local_envs(2, cfg, [BASE], (7,), env_factory=lambda c, v: FakeMatchEnv(fake_rows(30)),
                      teacher_factory=lambda: StubTeacher((FORWARD, 0, 1, 0)))
    model = DMNet(cfg, memory=True, aux=True)
    critic = Critic(model.head.in_features)
    pc = replace(PPOCfg(), horizon=16, mb_windows=2, epochs=1)
    roll = Collector(envs, 2, cfg, 'cpu', True).collect(model, critic, pc.horizon, REWARD)
    opts = torch.optim.Adam(model.parameters(), 1e-3), torch.optim.Adam(critic.parameters(), 1e-3)
    out = update(model, critic, *opts, roll, pc, 0.0, frozen=False, cfg=cfg,
                 demo=demo_batches([str(tmp_path / 'demo')], cfg, 2, 'cpu'), demo_w=0.1)
    assert math.isfinite(out['demo_ce']) and 0.0 <= out['demo_acc'] <= 1.0


def test_schedule_warms_up_then_anneals():
    pc = PPOCfg()
    assert schedule(pc, 0) == (pc.lr, pc.ks, pc.prior, pc.demo)
    lr, ks, pw, _ = schedule(pc, pc.steps)
    assert lr == pytest.approx(pc.lr * pc.lr_end) and ks == pytest.approx(pc.ks_end) and pw == pytest.approx(pc.prior_end)


def test_prior_kl_is_zero_at_the_start_and_positive_after():
    lg = torch.randn(3, 5, 28)
    assert prior_kl(lg, lg, 0.5).abs().max() < 1e-6 and (prior_kl(lg + torch.randn(3, 5, 28), lg) > 0).all()


def test_regions_separate_counts_per_map():
    g = Regions()
    for _ in range(100):
        g.step(20, 20, False)
    g.reset('map02')
    g.step(10, 10, True)
    assert g.step(REGION_SIZE + 10, 10, False)[0] == 1.0  # rare on map02
    g.reset('map03')
    g.step(10, 10, True)
    assert g.step(10, 10, False)[0] == 0.0  # home on map03 has no history from map02 yet


def test_critic_vec_zeroes_xy_when_map_pose_false():
    v_on = critic_vec(priv(px=123.0, py=456.0), 'patrol', 10, False, map_pose=True)
    v_off = critic_vec(priv(px=123.0, py=456.0), 'patrol', 10, False, map_pose=False)
    assert (v_on[11] != 0.0 or v_on[12] != 0.0) and v_off[11] == 0.0 and v_off[12] == 0.0
    assert v_off.shape == (PRIV_DIM,)


def test_map_variants_forbids_map05_and_builds_mix():
    from doomagent.dm.ppo import map_variants
    vs = map_variants(['map02', 'map03', 'map04'], 'cig_with_unknown.wad')
    assert [v.name for v in vs] == ['base', 'newmap_map03', 'newmap_map04']
    assert vs[1].pwads == ('cig_with_unknown.wad',)
    with pytest.raises(ValueError, match='map05'):
        map_variants(['map02', 'map05'], 'cig_with_unknown.wad')


def test_ppo_collect_and_update_with_mingru_residual_and_no_map_pose():
    torch.manual_seed(0)
    cfg = replace(DM, seg_len=8)
    envs = local_envs(2, cfg, [BASE], (7,), env_factory=lambda c, v: FakeMatchEnv(fake_rows(30)),
                      teacher_factory=lambda: StubTeacher((FORWARD, 0, 1, 0)))
    model = DMNet(cfg, memory=True, aux=True, spatial=True, rnn='mingru', residual=True)
    prior = DMNet(cfg, memory=True, aux=True, spatial=True, rnn='mingru', residual=True).eval()
    prior.load_state_dict(model.state_dict())
    critic = Critic(model.head.in_features)
    pc = replace(PPOCfg(), horizon=16, mb_windows=2, epochs=1, lr=1e-3, no_map_pose=True)
    roll = Collector(envs, 2, cfg, 'cpu', True).collect(model, critic, pc.horizon, REWARD)
    opts = torch.optim.Adam(model.parameters(), 1e-3), torch.optim.Adam(critic.parameters(), 1e-3)
    alpha0, wz0 = model.res_alpha.clone(), model.gru.wz.weight.clone()
    out = update(model, critic, *opts, roll, pc, 0.0, frozen=False, cfg=cfg, prior=prior, prior_w=0.1)
    assert all(math.isfinite(out[k]) for k in ('pg', 'aux', 'spatial', 'kl', 'prior_kl'))
    assert not torch.equal(alpha0, model.res_alpha) and not torch.equal(wz0, model.gru.wz.weight)


class _RichFakeEnv(FakeMatchEnv):
    """FakeMatchEnv extension supporting inventory, attack_ready, damage, objects, and enemy coords."""

    def _priv(self):
        from doomagent.dm.env import MapObject
        from doomagent.env import Label
        r = self.rows[self.t]
        ex, ey = r.get('enemy_pos', (500.0, 0.0))
        labels = [Label(1, 7, 'DoomPlayer', DM.width / 2 - 20.0, 40.0, 40.0, 40.0, ex, ey)] if r['bot'] else []
        objs = [MapObject(i + 1, name, x, y, 0.0) for i, (name, x, y) in enumerate(r.get('objects', ()))]
        return DMPrivileged(
            labels=labels, objects=objs, px=r['px'], py=r['py'], health=r['health'], ammo=r['ammo'],
            attack_ready=r.get('attack_ready', True), frags=r['frags'], deaths=r['deaths'],
            damage=r.get('damage', 0.0), hits=r['hits'], items=r['items'],
            players=len(self.player_frags), player_frags=self.player_frags, tic=4 * self.t,
            weapon=r['weapon'], weapon_ammo=r['ammo'],
            slot_ammo=r.get('slot_ammo', ()), owned=r.get('owned', ()),
        )


def _rich_row(**kw):
    base = row()
    base.update(kw)
    return base


def test_weapon_switch_weak_weapon_prior_kl_and_rollout_mixing():
    from doomagent.dm.actions import N_LOGITS
    from doomagent.dm.ppo import head_dists, sample_rollout_actions

    owned = (0, 1, 1, 1, 0, 0, 0, 0)
    ammo = (0, 0, 50, 10, 0, 0, 0, 0)
    rows = [_rich_row(first=(t == 0), weapon=2 if t < 6 else 3, owned=owned, slot_ammo=ammo) for t in range(8)]
    r = Runner(DM, [BASE], (7,), 0, env_factory=lambda c, v: _RichFakeEnv(rows), teacher=StubTeacher((0, 0, 0, 0)))
    r.start()
    acts = [(0, 0, 0, 1)] + [(0, 0, 0, 0)] * 5 + [(0, 0, 0, 1)]
    parts = np.stack([r.step(a)['parts'] for a in acts])
    assert parts[0, PARTS.index('weapon_switch')] == pytest.approx(1.0)
    assert parts[6, PARTS.index('weapon_switch')] == pytest.approx(-0.6)
    weak = parts[:, PARTS.index('weak_weapon')]
    assert not weak[:4].any() and weak[4] == 1.0 and weak[5] == 1.0 and weak[6] == 0.0

    lg = torch.zeros(2, N_LOGITS)
    lg_w = lg.clone()
    lg_w[:, -2:] = torch.tensor([[5.0, -5.0], [5.0, -5.0]])
    assert (prior_kl(lg_w, lg, skip_weapon=False) > 0).all()
    assert torch.allclose(prior_kl(lg_w, lg, skip_weapon=True), torch.zeros(2))

    torch.manual_seed(0)
    logits = torch.zeros(2, N_LOGITS)
    logits[:, -2:] = torch.tensor([[10.0, -10.0], [10.0, -10.0]])
    n_sw = 0
    for _ in range(400):
        act, lp = sample_rollout_actions(logits, temp=1.0, need_switch=[True, False], min_switch_p=0.20)
        n_sw += int(act[0, 3])
        assert int(act[1, 3]) == 0
        ds = head_dists(logits, 1.0)
        want_w_lp = math.log(0.20 if int(act[0, 3]) == 1 else 0.80)
        ref0 = sum(float(ds[k].log_prob(act[:, k])[0]) for k in range(3)) + want_w_lp
        assert float(lp[0]) == pytest.approx(ref0, abs=1e-5)
    assert 45 <= n_sw <= 120

    # Cooldown (4 steps) and cap (<= 2 paid presses per switch sequence), plus no mixing during cooldown.
    cd_rows = [_rich_row(first=(t == 0), weapon=2 if t < 13 else 3, owned=owned, slot_ammo=ammo) for t in range(16)]
    r_cd = Runner(DM, [BASE], (7,), 0, env_factory=lambda c, v: _RichFakeEnv(cd_rows), teacher=StubTeacher((0, 0, 0, 0)))
    rec0 = r_cd.start()
    assert rec0['need_weapon_switch'] is True
    rec1 = r_cd.step((0, 0, 0, 1))  # 1st paid (+1.0), cd -> 4
    assert rec1['parts'][PARTS.index('weapon_switch')] == pytest.approx(1.0)
    assert rec1['need_weapon_switch'] is False
    rec2 = r_cd.step((0, 0, 0, 1))  # spam during cd -> -0.6, cd resets -> 4
    assert rec2['parts'][PARTS.index('weapon_switch')] == pytest.approx(-0.6)
    assert rec2['need_weapon_switch'] is False
    for _ in range(3):
        rec_wait = r_cd.step((0, 0, 0, 0))
        assert rec_wait['need_weapon_switch'] is False
    rec_ready = r_cd.step((0, 0, 0, 0))  # 4th wait step -> cd reaches 0
    assert rec_ready['need_weapon_switch'] is True
    rec_paid2 = r_cd.step((0, 0, 0, 1))  # 2nd paid (+1.0), cd -> 4
    assert rec_paid2['parts'][PARTS.index('weapon_switch')] == pytest.approx(1.0)
    for _ in range(4):
        r_cd.step((0, 0, 0, 0))
    rec_paid3 = r_cd.step((0, 0, 0, 1))  # 3rd press before reaching want -> 0.0 (capped at 2)
    assert rec_paid3['parts'][PARTS.index('weapon_switch')] == pytest.approx(0.0)

    # Rollout mixing with min_switch_p=0.20 must not mix during cooldown and must not trigger false KL early_stop.
    torch.manual_seed(0)
    cfg = replace(DM, seg_len=8)
    mix_rows = [_rich_row(first=(t == 0), weapon=2, owned=owned, slot_ammo=ammo) for t in range(30)]
    envs = local_envs(2, cfg, [BASE], (7,), env_factory=lambda c, v: _RichFakeEnv(mix_rows),
                      teacher_factory=lambda: StubTeacher((0, 0, 0, 0)))
    m = DMNet(cfg, memory=True, aux=True, spatial=True)
    with torch.no_grad():
        m.head.bias[-2:] = torch.tensor([15.0, -15.0])  # P(weapon=1) ~ 0 unless mixed
    critic = Critic(m.head.in_features)
    pc = replace(PPOCfg(), horizon=16, mb_windows=2, epochs=2, lr=1e-5, weapon_switch_w=0.03)
    roll = Collector(envs, 2, cfg, 'cpu', True, min_switch_p=0.20).collect(m, critic, pc.horizon, REWARD)
    sw_act = roll['action'][..., 3]
    assert sw_act.sum() > 0
    for e in range(2):
        idxs = np.flatnonzero(sw_act[e])
        assert all(b - a >= 5 for a, b in zip(idxs, idxs[1:]))  # 4-step cooldown blocks consecutive presses
    opts = torch.optim.Adam(m.parameters(), 1e-5), torch.optim.Adam(critic.parameters(), 1e-4)
    out = update(m, critic, *opts, roll, pc, 0.0, frozen=False, cfg=cfg)
    assert out['early_stop'] is False and out['kl'] < pc.target_kl


def test_strong_hit_and_strong_kill_rewards():
    owned_ssg = (0, 1, 1, 1, 0, 0, 0, 0)
    ammo_ssg = (0, 0, 50, 10, 0, 0, 0, 0)
    owned_pistol = (0, 1, 1, 0, 0, 0, 0, 0)
    ammo_pistol = (0, 0, 50, 0, 0, 0, 0, 0)
    rows = [
        _rich_row(first=True, weapon=3, owned=owned_ssg, slot_ammo=ammo_ssg, damage=0.0, frags=0.0),
        _rich_row(weapon=3, owned=owned_ssg, slot_ammo=ammo_ssg, damage=40.0, frags=0.0),   # strong hit
        _rich_row(weapon=3, owned=owned_ssg, slot_ammo=ammo_ssg, damage=40.0, frags=0.0),   # wall shot (dmg=0)
        _rich_row(weapon=3, owned=owned_ssg, slot_ammo=ammo_ssg, damage=120.0, frags=1.0),  # strong hit + kill
        _rich_row(weapon=2, owned=owned_pistol, slot_ammo=ammo_pistol, damage=120.0, frags=1.0),
        _rich_row(weapon=2, owned=owned_pistol, slot_ammo=ammo_pistol, damage=135.0, frags=2.0),  # pistol hit+kill -> 0
        _rich_row(weapon=1, owned=(0, 1, 0, 0, 0, 0, 0, 0), slot_ammo=(0,) * 8, damage=135.0, frags=2.0),
        _rich_row(weapon=1, owned=(0, 1, 0, 0, 0, 0, 0, 0), slot_ammo=(0,) * 8, damage=150.0, frags=3.0),  # fist -> 0
    ]
    r = Runner(DM, [BASE], (7,), 0, env_factory=lambda c, v: _RichFakeEnv(rows), teacher=StubTeacher((0, 0, 0, 0)))
    r.start()
    parts = np.stack([r.step((0, 0, 1, 0))['parts'] for _ in range(len(rows) - 1)])
    sh, sk = parts[:, PARTS.index('strong_hit')], parts[:, PARTS.index('strong_kill')]
    assert sh.tolist() == [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert sk.tolist() == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]


def test_medkit_rewards_and_anti_exploit_guards():
    objs = (('Medikit', 300.0, 0.0),)
    rows = [
        _rich_row(first=True, health=40.0, px=0.0, objects=objs),
        _rich_row(health=40.0, px=50.0, objects=objs),
        _rich_row(health=40.0, px=20.0, objects=objs),
        _rich_row(health=40.0, px=40.0, objects=objs),
        _rich_row(health=40.0, px=80.0, objects=objs),
        _rich_row(health=40.0, px=295.0, objects=objs),
        _rich_row(health=65.0, px=300.0, objects=()),
        _rich_row(health=85.0, px=300.0, objects=()),
        _rich_row(health=90.0, px=300.0, objects=()),
        _rich_row(health=100.0, px=300.0, objects=()),
        _rich_row(health=190.0, px=300.0, objects=()),
    ]
    r = Runner(DM, [BASE], (7,), 0, env_factory=lambda c, v: _RichFakeEnv(rows),
               teacher=StubTeacher((0, 0, 0, 0)), medkit_search_w=0.0005)
    r.start()
    parts = np.stack([r.step((0, 0, 0, 0))['parts'] for _ in range(len(rows) - 1)])
    ms = parts[:, PARTS.index('medkit_search')]
    assert ms[0] == pytest.approx(50.0)
    assert ms[1] == 0.0 and ms[2] == 0.0  # step back then forward cannot re-farm
    assert ms[3] == pytest.approx(30.0)
    assert ms.sum() * 0.0005 <= 0.15 + 1e-8  # capped at +0.15
    assert parts[5, PARTS.index('medkit_low')] == 1.0
    assert parts[6, PARTS.index('medkit_mid')] == 1.0
    assert parts[8, PARTS.index('medkit_high')] == 1.0
    assert parts[9, PARTS.index('medkit_high')] == 0.0  # Soulsphere >100 HP not penalized

    med = (('Medikit', 100.0, 0.0),)
    arows = [
        _rich_row(first=True, health=90.0, px=0.0, bot=False, objects=med),
        _rich_row(health=90.0, px=20.0, bot=False, objects=med),
        _rich_row(health=90.0, px=40.0, bot=False, objects=med),
        _rich_row(health=90.0, px=60.0, bot=True, objects=med),
    ]
    r2 = Runner(DM, [BASE], (7,), 0, env_factory=lambda c, v: _RichFakeEnv(arows), teacher=StubTeacher((0, 0, 0, 0)))
    r2.start()
    aparts = np.stack([r2.step((0, 0, 0, 0))['parts'] for _ in range(len(arows) - 1)])
    assert aparts[1, PARTS.index('medkit_approach')] == 1.0
    assert aparts[2, PARTS.index('medkit_approach')] == 0.0  # never penalize in combat


def test_chase_find_kill_and_flicker_cooldown_guards():
    rows = (
        [_rich_row(first=True, bot=True, px=0.0, enemy_pos=(500.0, 0.0))]
        + [_rich_row(bot=False, px=120.0) for _ in range(4)]  # 4 steps (< 6): flicker
        + [_rich_row(bot=True, px=120.0, enemy_pos=(500.0, 0.0))]  # t=5: flicker ends
        + [_rich_row(bot=False, px=120.0 + 20.0 * k) for k in range(1, 7)]  # t=6..11: 6 steps, moved 120 >= 96
        + [_rich_row(bot=True, px=240.0, enemy_pos=(500.0, 0.0))]  # t=12: chase_find triggers
        + [_rich_row(bot=True, px=240.0, frags=1.0)]  # t=13: chase_kill triggers
        + [_rich_row(bot=False, px=260.0 + 20.0 * k, frags=1.0) for k in range(1, 8)]  # t=14..20: inside cooldown
        + [_rich_row(bot=True, px=400.0, frags=1.0)]  # t=21: blocked by 40-step cooldown
    )
    r = Runner(DM, [BASE], (7,), 0, env_factory=lambda c, v: _RichFakeEnv(rows), teacher=StubTeacher((0, 0, 0, 0)))
    r.start()
    parts = np.stack([r.step((0, 0, 0, 0))['parts'] for _ in range(len(rows) - 1)])
    cf, ck = parts[:, PARTS.index('chase_find')], parts[:, PARTS.index('chase_kill')]
    assert cf[4] == 0.0  # < 6 steps flicker blocked
    assert cf[11] == 1.0 and cf.sum() == 1.0  # triggers once, cooldown blocks t=21
    assert ck[12] == 1.0 and ck.sum() == 1.0


def test_rapid_hit_kill_and_hesitate_ssg_reload():
    rows = [
        _rich_row(first=True, bot=True, attack_ready=True, ammo=10.0, damage=0.0),
        _rich_row(bot=True, attack_ready=False, ammo=8.0, damage=50.0),   # step 0: rapid shot hit -> streak 1
        _rich_row(bot=True, attack_ready=False, ammo=8.0, damage=50.0),   # reload 1
        _rich_row(bot=True, attack_ready=False, ammo=8.0, damage=50.0),   # reload 2
        _rich_row(bot=True, attack_ready=True, ammo=8.0, damage=50.0),    # ready again
        _rich_row(bot=True, attack_ready=True, ammo=6.0, damage=120.0, frags=1.0),  # rapid shot kill -> streak 2
        _rich_row(bot=True, attack_ready=True, ammo=6.0, damage=120.0, frags=1.0),
        _rich_row(bot=True, attack_ready=True, ammo=6.0, damage=120.0, frags=1.0),
        _rich_row(bot=True, attack_ready=True, ammo=6.0, damage=120.0, frags=1.0),
        _rich_row(bot=True, attack_ready=True, ammo=6.0, damage=120.0, frags=1.0),  # step 8: 4th idle_ready -> hesitate
        _rich_row(bot=True, attack_ready=True, ammo=4.0, damage=160.0, frags=1.0),  # step 9: shot after idle=4 -> no rapid
    ]
    actions = [
        (0, 0, 1, 0),  # step 0: fire
        (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0),  # steps 1..3: reload/wait
        (0, 0, 1, 0),  # step 4: rapid fire
        (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0),  # steps 5..8: hesitate
        (0, 0, 1, 0),  # step 9: delayed shot
    ]
    r = Runner(DM, [BASE], (7,), 0, env_factory=lambda c, v: _RichFakeEnv(rows), teacher=StubTeacher((0, 0, 0, 0)))
    r.start()
    parts = np.stack([r.step(a)['parts'] for a in actions])
    assert parts[0, PARTS.index('rapid_hit')] == 1.0
    assert not parts[1:4, PARTS.index('hesitate')].any()  # reload not penalized
    assert parts[4, PARTS.index('rapid_hit')] == 2.0 and parts[4, PARTS.index('rapid_kill')] == 2.0
    assert parts[8, PARTS.index('hesitate')] == 1.0
    assert parts[9, PARTS.index('rapid_hit')] == 0.0


def test_osc_turn_smooth_dmg_taken_and_region_once():
    from doomagent.dm.actions import turn_index

    xs = [0.0, 20.0, 40.0, 64.0, 80.0, 100.0, 120.0, 80.0, 20.0, 20.0]
    rows = [_rich_row(first=(t == 0), px=x, bot=(t == 9), health=100.0 if t != 4 else 75.0) for t, x in enumerate(xs)]
    r = Runner(DM, [BASE], (7,), 0, env_factory=lambda c, v: _RichFakeEnv(rows), teacher=StubTeacher((0, 0, 0, 0)))
    r.start()
    turns = [turn_index(20.0), turn_index(-20.0)] + [0] * (len(xs) - 3)
    parts = np.stack([r.step((0, tn, 0, 0))['parts'] for tn in turns])
    assert parts[1, PARTS.index('turn_smooth')] > 1.0
    assert parts[3, PARTS.index('dmg_taken')] == pytest.approx(25.0)
    assert parts[7, PARTS.index('osc')] == 1.0  # returned to cell 0 after span > 96 and lag >= 6
    assert parts[8, PARTS.index('osc')] == 0.0 and parts[8, PARTS.index('turn_smooth')] == 0.0  # 0 in combat

    g = Regions(once=True)
    g.step(10, 10, True)
    for _ in range(99):
        g.step(20, 20, False)
    assert g.step(REGION_SIZE + 10, 10, False)[0] == 1.0
    g.step(10, 10, False)
    g.t += REVISIT_STEPS + 1
    assert g.step(REGION_SIZE + 10, 10, False)[0] == 0.0  # once=True never pays twice in same match
    g.reset()
    g.step(10, 10, True)
    assert g.step(REGION_SIZE + 10, 10, False)[0] == 1.0
