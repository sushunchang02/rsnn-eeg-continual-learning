"""Recurrent spiking neural network (RSNN) — the core model of this project.

Implements the proposal's discrete-time recurrent spiking dynamics
(equations 21–22 of the grant):

    U_t = lambda * U_{t-1} + W_in X_t + W_rec S_{t-1} - V_reset S_{t-1}
    S_t = I(U_t >= V_th)

with surrogate-gradient backpropagation (fast-sigmoid) and truncated BPTT.
The forward pass can record the full internal state trajectory
H_t = {membrane potential, spikes, synaptic input} — the observation window
for the state-synapse mechanism study (task-relevant key states S_r,
reorganisable states S_n, and their drift D_r / D_n).

This is the champion configuration selected by the architecture search
(subject-independent CHB-MIT, ordered 70/15/15 split, test AUC 0.903).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class FastSigmoidSurrogate(torch.autograd.Function):
    """Spike operator with fast-sigmoid surrogate gradient."""

    @staticmethod
    def forward(ctx, u, threshold, slope):
        ctx.save_for_backward(u)
        ctx.threshold = float(threshold)
        ctx.slope = float(slope)
        return (u >= threshold).to(u.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        (u,) = ctx.saved_tensors
        x = (u - ctx.threshold) * ctx.slope
        grad = ctx.slope / (1.0 + x.abs()) ** 2
        return grad_out * grad, None, None


class RSNN(nn.Module):
    """Single-layer recurrent spiking network with linear readout.

    Parameters
    ----------
    n_in : int
        Number of input units (encoded EEG channels per time step).
    n_hidden : int
        Number of recurrent spiking neurons.
    n_out : int
        Number of output classes.
    tau_mem : float
        Membrane time constant (steps); lambda = exp(-dt / tau_mem).
    dt : float
        Simulation step.
    threshold : float
        Firing threshold V_th.
    reset : str
        "subtract": U -= V_reset on spike (eq. 21); "zero": hard reset.
    v_reset : float or None
        Reset amount for "subtract"; defaults to ``threshold``.
    slope : float
        Surrogate gradient slope.
    use_layernorm : bool
        LayerNorm on the pre-activation (W_in X + W_rec S); implementation
        stabiliser, off preserves eq. 21 exactly.
    learn_beta : bool
        Make the membrane decay lambda learnable per neuron.
    readout : str
        "mean" | "last" | "max" time aggregation of the linear readout.
    rec_scale : float
        Multiplies the random initialisation of W_rec (values < 1 weaken the
        recurrence so the input signal is not washed out by LayerNorm).
    bptt_chunk : int or None
        If set, truncate backpropagation through time to this many steps by
        detaching (mem, spk) at chunk boundaries — standard stabiliser for
        long sequences, keeps the surrogate-gradient Jacobian product
        bounded (full 128-step BPTT overflows fp32 at slope >= 10).
    """

    def __init__(
        self,
        n_in,
        n_hidden,
        n_out,
        tau_mem=20.0,
        dt=1.0,
        threshold=1.0,
        reset="subtract",
        v_reset=None,
        slope=10.0,
        use_layernorm=True,
        learn_beta=False,
        readout="mean",
        bptt_chunk=None,
        rec_scale=1.0,
    ):
        super().__init__()
        self.n_in = int(n_in)
        self.n_hidden = int(n_hidden)
        self.n_out = int(n_out)
        self.threshold = float(threshold)
        self.reset = reset
        self.v_reset = float(v_reset if v_reset is not None else threshold)
        self.slope = float(slope)
        self.readout = readout
        self.bptt_chunk = bptt_chunk

        lam = math.exp(-float(dt) / float(tau_mem))
        beta = torch.full((n_hidden,), lam, dtype=torch.float32)
        self.beta = nn.Parameter(beta, requires_grad=learn_beta)

        self.W_in = nn.Linear(self.n_in, self.n_hidden)
        self.W_rec = nn.Linear(self.n_hidden, self.n_hidden, bias=False)
        if rec_scale != 1.0:
            with torch.no_grad():
                self.W_rec.weight.mul_(float(rec_scale))
        self.norm = nn.LayerNorm(self.n_hidden) if use_layernorm else nn.Identity()
        self.fc_out = nn.Linear(self.n_hidden, self.n_out)

    def initial_state(self, batch, device, dtype):
        mem = torch.zeros(batch, self.n_hidden, device=device, dtype=dtype)
        spk = torch.zeros(batch, self.n_hidden, device=device, dtype=dtype)
        return mem, spk

    def forward(self, x, return_states=False, ablate_mask=None):
        """Run the network.

        Parameters
        ----------
        x : (B, T, n_in) input spike/continuous sequence.
        return_states : bool
            If True, also return recorded internal states (detached).
        ablate_mask : (H,) float tensor or None
            If given, multiplies every spike vector with this mask (entries 0
            silence the corresponding neuron). Controlled perturbation of a
            state component h_j (proposal eq. 33): ablating neuron j removes
            its spikes from both the recurrence and the readout while its
            membrane keeps integrating.

        Returns
        -------
        logits : (B, n_out)
        states : dict with "mem", "spk", "syn" of shape (B, H, T) — only if
            ``return_states``.
        """
        B, T, _ = x.shape
        device, dtype = x.device, x.dtype
        mem, spk = self.initial_state(B, device, dtype)
        out_accum = torch.zeros(B, T, self.n_out, device=device, dtype=dtype)

        rec_states = return_states
        recs = {}
        if rec_states:
            for k in ("mem", "spk", "syn"):
                recs[k] = torch.zeros(B, self.n_hidden, T, device=device, dtype=dtype)

        beta = self.beta.clamp(0.0, 1.0) if self.beta.requires_grad else self.beta

        for t in range(T):
            if self.bptt_chunk and t > 0 and (t % self.bptt_chunk == 0):
                mem = mem.detach()
                spk = spk.detach()

            syn = self.W_in(x[:, t]) + self.W_rec(spk)
            pre = self.norm(syn)
            new_mem = beta * mem + pre
            new_spk = FastSigmoidSurrogate.apply(new_mem, self.threshold, self.slope)
            if ablate_mask is not None:
                new_spk = new_spk * ablate_mask

            if self.reset == "subtract":
                mem = new_mem - self.v_reset * new_spk
            elif self.reset == "zero":
                mem = new_mem * (1.0 - new_spk)
            else:
                raise ValueError(f"Unknown reset mode: {self.reset}")

            spk = new_spk
            out_accum[:, t] = self.fc_out(spk)

            if rec_states:
                recs["syn"][:, :, t] = syn.detach()
                recs["mem"][:, :, t] = mem.detach()
                recs["spk"][:, :, t] = spk.detach()

        if self.readout == "mean":
            logits = out_accum.mean(dim=1)
        elif self.readout == "last":
            logits = out_accum[:, -1]
        elif self.readout == "max":
            logits = out_accum.max(dim=1).values
        else:
            raise ValueError(f"Unknown readout: {self.readout}")

        if rec_states:
            return logits, recs
        return logits

    @torch.no_grad()
    def record_states(self, x):
        """Convenience wrapper: forward in eval mode returning detached states."""
        was_training = self.training
        self.eval()
        logits, states = self.forward(x, return_states=True)
        if was_training:
            self.train()
        return logits, states
