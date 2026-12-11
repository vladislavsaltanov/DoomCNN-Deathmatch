"""Windows 11 / RTX 3060 Ti rollout acceleration: CPU sampling + T=1 CUDA Graph for CorticalLoop.

Safety invariants:
- Single active CUDA Graph per fixed (B, T=1) with double state buffers (no aliasing races).
- Zero GPU->CPU sync inside capture; collect_diag stays False inside graph replay.
- Explicit close() releases graph pool and clears CUDA cache outside the hot loop.
"""
import gc

import numpy as np
import torch
import torch.nn.functional as F

from doomagent.dm.actions import HEAD_SIZES, VEC_DIM
from doomagent.dm.corticalloop import CorticalLoop, D_NAV

OUT_DIM = HEAD_SIZES[0] + HEAD_SIZES[0] * HEAD_SIZES[1] + HEAD_SIZES[2] + HEAD_SIZES[3] + 1


def _sample_categorical_cpu(
    probs: torch.Tensor,
    log_probs: torch.Tensor,
    generator: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    act = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
    lp = log_probs.gather(-1, act.unsqueeze(-1)).squeeze(-1)
    return act, lp


def sample_actions_cpu(
    lg_move: torch.Tensor,
    lg_turn_all: torch.Tensor,
    lg_fire: torch.Tensor,
    lg_weapon: torch.Tensor,
    temp: float = 1.0,
    min_switch_p: float = 0.0,
    need_switch: np.ndarray | list[bool] | torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """[Query] Sample (B, 4) actions and compute behavior & policy log-probs on CPU in one pass."""
    if temp <= 0.0:
        raise ValueError(f'temp must be > 0, got {temp}')
    inv_t = 1.0 / float(temp)
    lm = lg_move.detach().to(device='cpu', dtype=torch.float32) * inv_t
    lta = lg_turn_all.detach().to(device='cpu', dtype=torch.float32) * inv_t
    lf = lg_fire.detach().to(device='cpu', dtype=torch.float32) * inv_t
    lw = lg_weapon.detach().to(device='cpu', dtype=torch.float32) * inv_t

    B = lm.shape[0]
    lp_m_all = F.log_softmax(lm, dim=-1)
    a_move, lp_move = _sample_categorical_cpu(lp_m_all.exp(), lp_m_all, generator)

    lt = lta[torch.arange(B), a_move]
    lp_t_all = F.log_softmax(lt, dim=-1)
    a_turn, lp_turn = _sample_categorical_cpu(lp_t_all.exp(), lp_t_all, generator)

    lp_f_all = F.log_softmax(lf, dim=-1)
    a_fire, lp_fire = _sample_categorical_cpu(lp_f_all.exp(), lp_f_all, generator)

    lp_w_pol_all = F.log_softmax(lw, dim=-1)
    pw_pol = lp_w_pol_all.exp()
    if min_switch_p > 0.0 and need_switch is not None:
        need = torch.as_tensor(need_switch, dtype=torch.bool, device='cpu')
        low = need & (pw_pol[:, 1] < float(min_switch_p))
        if bool(low.any()):
            pw_beh = pw_pol.clone()
            pw_beh[:, 1] = torch.where(low, torch.full_like(pw_beh[:, 1], float(min_switch_p)), pw_beh[:, 1])
            pw_beh[:, 0] = torch.where(low, 1.0 - float(min_switch_p), pw_beh[:, 0])
            a_wep = torch.multinomial(pw_beh, 1, generator=generator).squeeze(-1)
            lp_wep_beh = torch.log(pw_beh.gather(-1, a_wep.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12))
            lp_wep_pol = lp_w_pol_all.gather(-1, a_wep.unsqueeze(-1)).squeeze(-1)
            base_lp = lp_move + lp_turn + lp_fire
            actions = torch.stack([a_move, a_turn, a_fire, a_wep], dim=-1)
            return actions, base_lp + lp_wep_beh, base_lp + lp_wep_pol

    a_wep, lp_wep = _sample_categorical_cpu(pw_pol, lp_w_pol_all, generator)
    pol_lp = lp_move + lp_turn + lp_fire + lp_wep
    actions = torch.stack([a_move, a_turn, a_fire, a_wep], dim=-1)
    return actions, pol_lp, pol_lp


class CorticalLoopRolloutGraph:
    """Static-buffer T=1 CUDA Graph runner for CorticalLoop (with eager fallback via use_cuda_graph=False)."""

    def __init__(
        self,
        model: CorticalLoop,
        batch_size: int = 8,
        num_loops: int = 4,
        zero_plan: bool = False,
        device: str | torch.device = 'cuda',
        use_cuda_graph: bool = True,
    ):
        self.model = model
        self.batch_size = int(batch_size)
        self.num_loops = int(num_loops)
        self.zero_plan = bool(zero_plan)
        self.device = torch.device(device)
        self.use_cuda_graph = bool(use_cuda_graph) and self.device.type == 'cuda'
        self.graph: torch.cuda.CUDAGraph | None = None

        B = self.batch_size
        dev = self.device
        self.in_frame_u8 = torch.zeros((B, 1, 240, 320), dtype=torch.uint8, device=dev)
        self.in_vec = torch.zeros((B, VEC_DIM), dtype=torch.float32, device=dev)
        self.in_prev_act = torch.zeros((B, 4), dtype=torch.long, device=dev)
        self.in_first = torch.zeros((B, 1), dtype=torch.bool, device=dev)
        self.in_match_first = torch.zeros((B, 1), dtype=torch.bool, device=dev)
        self.out_packed = torch.zeros((B, OUT_DIM), dtype=torch.float32, device=dev)

        pin = dev.type == 'cuda'
        self.cpu_frame_u8 = torch.zeros((B, 1, 240, 320), dtype=torch.uint8, pin_memory=pin)
        self.cpu_vec = torch.zeros((B, VEC_DIM), dtype=torch.float32, pin_memory=pin)
        self.cpu_prev_act = torch.zeros((B, 4), dtype=torch.long, pin_memory=pin)
        self.cpu_first = torch.zeros((B, 1), dtype=torch.bool, pin_memory=pin)
        self.cpu_match_first = torch.zeros((B, 1), dtype=torch.bool, pin_memory=pin)
        self.out_cpu = torch.zeros((B, OUT_DIM), dtype=torch.float32, pin_memory=pin)

        self.state_curr = model.init_state(B, device=dev)
        if self.use_cuda_graph:
            self._capture()

    def _step_into_buffers(self) -> None:
        h_s1, p_pre, next_st, _, _, trk_dm, trk_dt, _trk_aux = self.model.encode_trunk(
            self.in_frame_u8.unsqueeze(1),
            self.in_vec.unsqueeze(1),
            state=self.state_curr,
            prev_actions=self.in_prev_act.unsqueeze(1),
            first=self.in_first,
            match_first=self.in_match_first,
            num_loops=self.num_loops,
            collect_diag=False,
        )
        lg_m, lg_ta, lg_f, lg_w, val = self.model.decode_all_turn_logits_step(
            h_s1, p_pre=p_pre, zero_plan=self.zero_plan, trk_dmove=trk_dm, trk_dturn=trk_dt,
        )
        self.out_packed.copy_(torch.cat([lg_m, lg_ta.reshape(self.batch_size, -1), lg_f, lg_w, val], dim=-1))
        self.state_curr.copy_from_(next_st)

    def _capture(self) -> None:
        self.model.eval()
        prev_diag = self.model.collect_diag
        self.model.collect_diag = False
        try:
            capture_stream = torch.cuda.Stream(device=self.device)
            with torch.no_grad(), torch.cuda.stream(capture_stream):
                for _ in range(3):
                    self._step_into_buffers()
            torch.cuda.synchronize(self.device)
            self.reset()
            self.graph = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(self.graph, stream=capture_stream):
                self._step_into_buffers()
            torch.cuda.synchronize(self.device)
        finally:
            self.model.collect_diag = prev_diag

    def reset(self) -> None:
        """[Command] Reset all environment states in-place without recapturing the graph."""
        self.state_curr.copy_from_(self.model.init_state(self.batch_size, device=self.device))

    @torch.no_grad()
    def step(
        self,
        frame_u8: np.ndarray | torch.Tensor,
        vec: np.ndarray | torch.Tensor,
        prev_act: np.ndarray | torch.Tensor,
        first: np.ndarray | torch.Tensor,
        match_first: np.ndarray | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """[Command] Run one T=1 step and return CPU logits (move, turn_all, fire, weapon, value)."""
        self.cpu_frame_u8.copy_(torch.as_tensor(frame_u8, dtype=torch.uint8).reshape(self.batch_size, 1, 240, 320))
        self.cpu_vec.copy_(torch.as_tensor(vec, dtype=torch.float32).reshape(self.batch_size, VEC_DIM))
        self.cpu_prev_act.copy_(torch.as_tensor(prev_act, dtype=torch.long).reshape(self.batch_size, 4))
        self.cpu_first.copy_(torch.as_tensor(first, dtype=torch.bool).reshape(self.batch_size, 1))
        self.cpu_match_first.copy_(torch.as_tensor(match_first, dtype=torch.bool).reshape(self.batch_size, 1))

        nb = self.device.type == 'cuda'
        self.in_frame_u8.copy_(self.cpu_frame_u8, non_blocking=nb)
        self.in_vec.copy_(self.cpu_vec, non_blocking=nb)
        self.in_prev_act.copy_(self.cpu_prev_act, non_blocking=nb)
        self.in_first.copy_(self.cpu_first, non_blocking=nb)
        self.in_match_first.copy_(self.cpu_match_first, non_blocking=nb)

        if self.graph is not None:
            self.graph.replay()
        else:
            self.model.eval()
            self._step_into_buffers()

        self.out_cpu.copy_(self.out_packed, non_blocking=False)
        o = self.out_cpu
        m_end = HEAD_SIZES[0]
        t_end = m_end + HEAD_SIZES[0] * HEAD_SIZES[1]
        f_end = t_end + HEAD_SIZES[2]
        w_end = f_end + HEAD_SIZES[3]
        lg_move = o[:, :m_end].clone()
        lg_turn_all = o[:, m_end:t_end].view(self.batch_size, HEAD_SIZES[0], HEAD_SIZES[1]).clone()
        lg_fire = o[:, t_end:f_end].clone()
        lg_weapon = o[:, f_end:w_end].clone()
        value = o[:, w_end:w_end + 1].clone()
        return lg_move, lg_turn_all, lg_fire, lg_weapon, value

    def close(self) -> None:
        """[Command] Release CUDA Graph handle and private memory pool."""
        if self.graph is not None:
            del self.graph
            self.graph = None
        gc.collect()
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()

    def __enter__(self) -> 'CorticalLoopRolloutGraph':
        return self

    def __exit__(self, *exc) -> None:
        self.close()
