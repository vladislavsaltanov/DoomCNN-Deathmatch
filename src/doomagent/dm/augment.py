import torch
import torch.nn.functional as F


def _uniform(n, lo, hi, dev):
    return torch.empty(n, 1, 1, 1, device=dev).uniform_(lo, hi)


def frame_augment(obs, max_shift=6):
    # whole-frame changes only: gamma, contrast, noise, a vertical shift (no horizontal shift: it
    # would move the crosshair against the target). obs: (B, C, H, W) float in [0, 1]; one set of
    # parameters per sample, so a stack or a whole M1 window (flattened into C) changes together.
    B, dev = obs.shape[0], obs.device
    x = obs.clamp(0, 1) ** torch.exp(_uniform(B, -0.4, 0.4, dev))
    x = (x - 0.5) * _uniform(B, 0.7, 1.3, dev) + 0.5
    x = x + torch.randn_like(x) * _uniform(B, 0.0, 0.03, dev)
    if max_shift > 0:
        dy = int(torch.randint(-max_shift, max_shift + 1, ()).item())
        if dy:
            pad = abs(dy)
            p = F.pad(x, (0, 0, pad, pad), mode='replicate')
            x = p[:, :, pad - dy:pad - dy + x.shape[2]]
    return x.clamp(0, 1)


def window_shift(x, max_shift, generator=None):
    # x (B, ..., H, W), any dtype: one random shift (dx, dy) in [-max_shift, max_shift] per sample, the same for
    # everything inside the sample (all the frames of an M1 window or of a stack, so the motion between them stays
    # what it was), the border pixels repeated (replicate pad and crop). The picture moves by (-dx, -dy).
    B, H, W = x.shape[0], x.shape[-2], x.shape[-1]
    dx = torch.randint(-max_shift, max_shift + 1, (B,), generator=generator).to(x.device)
    dy = torch.randint(-max_shift, max_shift + 1, (B,), generator=generator).to(x.device)
    rows = (torch.arange(H, device=x.device)[None] + dy[:, None]).clamp(0, H - 1)
    cols = (torch.arange(W, device=x.device)[None] + dx[:, None]).clamp(0, W - 1)
    return torch.stack([x[b][..., rows[b][:, None], cols[b][None, :]] for b in range(B)])


def window_jitter(x, amount, generator=None):
    # brightness and contrast, each scaled by a factor in [1 - amount, 1 + amount], one pair per sample for
    # everything inside it; uint8 stays uint8
    B = x.shape[0]
    hi = 255.0 if x.dtype == torch.uint8 else 1.0
    shape = (B,) + (1,) * (x.dim() - 1)
    b, c = (torch.empty(B).uniform_(1 - amount, 1 + amount, generator=generator).to(x.device).view(shape)
            for _ in range(2))
    f = x.float()
    m = f.mean(dim=tuple(range(1, x.dim())), keepdim=True)
    y = ((f - m) * c + m * b).clamp(0, hi)
    return y.round().to(torch.uint8) if x.dtype == torch.uint8 else y
