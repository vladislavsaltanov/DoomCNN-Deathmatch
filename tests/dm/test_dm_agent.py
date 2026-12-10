import inspect
from dataclasses import astuple

import numpy as np

from dmfiles import Poison
from doomagent.dm.agent import DMAgent, DMChooser, agent_chooser
from doomagent.dm.actions import HEAD_SIZES, VEC_DIM
from doomagent.dm.config import DM
from doomagent.dm.env import DMObs
from doomagent.dm.model import DMNet


def ob(seed=0, first=False):
    g = np.random.default_rng(seed)
    return DMObs(g.integers(0, 255, (4, DM.height, DM.width), dtype=np.uint8),
                 g.random(VEC_DIM).astype(np.float32), first)


def test_agent_takes_pixels_vec_and_first_only():
    assert list(inspect.signature(DMAgent.act).parameters) == ['self', 'frames', 'vec', 'first']
    assert list(inspect.signature(DMAgent.explain).parameters) == ['self', 'frames', 'vec', 'first']
    m = DMNet(DM, memory=True)
    DMChooser(m.state_dict(), True)(ob(first=True), Poison())
    agent_chooser(DMAgent(m))(ob(first=True), Poison())


def test_act_is_a_tuple_of_heads():
    a = DMAgent(DMNet(DM, memory=False).eval())
    act = a.act(*astuple(ob(0, first=True)))
    info = a.explain(*astuple(ob(0, first=True)))
    assert isinstance(act, tuple) and len(act) == 4 and all(0 <= v < k for v, k in zip(act, HEAD_SIZES))
    assert [p.shape[0] for p in info['probs']] == list(HEAD_SIZES) and info['action'] == act


def test_first_resets_the_memory():
    m = DMNet(DM, memory=True).eval()
    a = DMAgent(m)
    for i in range(5):
        a.act(*astuple(ob(i, first=i == 0)))
    fresh = DMAgent(m).explain(*astuple(ob(9, first=True)))
    again = a.explain(*astuple(ob(9, first=True)))
    assert np.allclose(fresh['h'], again['h']) and fresh['action'] == again['action']


def test_chooser_resets_between_matches():
    m = DMNet(DM, memory=True)
    c = DMChooser(m.state_dict(), True)
    seq = [ob(i, first=i == 0) for i in range(8)]
    first_run = [c(o, None) for o in seq]
    c.reset()
    fresh = DMChooser(m.state_dict(), True)  # one new chooser for the whole match, not one per step
    assert [c(o, None) for o in seq] == first_run == [fresh(o, None) for o in seq]


def test_reset_every_step_equals_first_every_step():
    m = DMNet(DM, memory=True).eval()
    a, b = DMAgent(m, reset_every_step=True), DMAgent(m)
    for i in range(6):
        o = ob(i)
        assert a.act(o.frames, o.vec, False) == b.act(o.frames, o.vec, True)


def test_explain_chains_the_hidden_state():
    a = DMAgent(DMNet(DM, memory=True).eval())
    e1 = a.explain(*astuple(ob(0, first=True)))
    e2 = a.explain(*astuple(ob(1)))
    assert np.allclose(e2['h_prev'], e1['h']) and e1['z'].shape == (512,)


def test_chooser_trace_rows():
    m = DMNet(DM, memory=True)
    c = DMChooser(m.state_dict(), True, keep_trace=True)
    for i in range(5):
        c(ob(i, first=i == 0), None)
    t = c.take_trace()
    assert t['feat'].shape == (5, 512) and t['h'].shape == (5, 512) and c.take_trace()['feat'].shape[0] == 0
    assert c.steps == 0 or c.steps == 5


def test_reset_every_n_empties_the_memory_after_n_steps():
    m = DMNet(DM, memory=True).eval()
    a, b = DMAgent(m, reset_every_step=3), DMAgent(m)
    for i in range(7):
        o = ob(i, first=i % 3 == 0)
        ia, ib = a.explain(*astuple(o)), b.explain(*astuple(o))
        assert np.allclose(ia['h'], ib['h']) and ia['action'] == ib['action']
    c = DMAgent(m)
    for i in range(7):
        c.act(*astuple(ob(i, first=i == 0)))
    assert not np.allclose(a.explain(*astuple(ob(7)))['h'], c.explain(*astuple(ob(7)))['h'])


def test_sample_action_ids_reproducible_and_fire_weapon_argmax():
    import torch
    from doomagent.dm.agent import sample_action_ids
    from doomagent.dm.model import split_logits
    torch.manual_seed(0)
    lg = torch.randn(28)  # HEAD_SIZES [9,15,2,2]
    parts = split_logits(lg)
    argmax_all = tuple(int(p.argmax()) for p in parts)
    assert sample_action_ids(lg, 0.0, torch.Generator()) == argmax_all
    g1 = torch.Generator().manual_seed(7)
    a1 = [sample_action_ids(lg, 0.7, g1) for _ in range(8)]
    g2 = torch.Generator().manual_seed(7)
    a2 = [sample_action_ids(lg, 0.7, g2) for _ in range(8)]
    assert a1 == a2  # seeded reproducibility
    assert all(x[2] == argmax_all[2] and x[3] == argmax_all[3] for x in a1)  # combat heads untouched
    assert any(x != argmax_all for x in a1)  # sampling actually moves move/turn
