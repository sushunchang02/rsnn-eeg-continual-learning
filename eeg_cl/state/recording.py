"""Recording of internal state representations from a trained RSNN.

For every window we aggregate the spike state trajectory into a per-neuron
fingerprint z_i = mean_t S_t (H,) — the working "state component" h_j for the
S_r / S_n identification (proposal eq. 28-33). Ablated runs silence one
neuron to measure its functional contribution (eq. 33).
"""

from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def collect_representations(model, loader, device, ablate=None, amp=True):
    """Run the model over a loader and collect per-window state summaries.

    Parameters
    ----------
    model : RSNN (switched to eval mode inside)
    loader : yields (spikes, y, patients)
    device : torch device
    ablate : int or None
        Neuron index to silence (spikes forced to 0 along the whole
        trajectory); None = intact network.
    amp : bf16 autocast (matches training-time dtype behaviour)

    Returns
    -------
    z : (N, H) float32 — per-neuron mean spike rate per window
    y : (N,) int
    probs : (N,) float — P(seizure)
    patients : list[str]
    """
    was_training = model.training
    model.eval()

    mask = None
    if ablate is not None:
        mask = torch.ones(model.n_hidden, device=device)
        idx = torch.as_tensor(ablate, dtype=torch.long).reshape(-1)
        mask[idx] = 0.0

    zs, ys, ps, pats = [], [], [], []
    for xb, yb, pb in loader:
        xb = xb.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device == "cuda"):
            logits, states = model(xb, return_states=True, ablate_mask=mask)
        zs.append(states["spk"].float().mean(dim=2).cpu())
        ps.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())
        ys.append(yb.numpy())
        pats.extend(pb)

    if was_training:
        model.train()
    return torch.cat(zs).numpy(), np.concatenate(ys), np.concatenate(ps), pats
