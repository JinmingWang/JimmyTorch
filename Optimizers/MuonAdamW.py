"""Muon for hidden matrices and AdamW for the remaining dense parameters.

Algorithm and scaling references:
https://github.com/KellerJordan/Muon
https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html
"""
import math
from typing import Literal

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.adamw import adamw


_CONV = (nn.Conv1d, nn.Conv2d, nn.Conv3d)
_HEAD_NAMES = {"head", "heads", "classifier", "lm_head", "output", "output_layer", "fc_out", "logits"}


def _hiddenWeights(model):
    """Conservative registration-order heuristic. A shared exclusion always wins."""
    candidates, excluded = set(), set()
    first_conv = True
    has_head = False
    attention_outputs = set()
    last_linear = None
    for name, module in model.named_modules(remove_duplicate=False):
        if name.rsplit(".", 1)[-1].lower() in _HEAD_NAMES:
            has_head = True
            excluded.update(module.parameters())
        if isinstance(module, nn.Linear):
            candidates.add(module.weight)
            last_linear = module.weight
        elif isinstance(module, _CONV):
            if first_conv:
                excluded.add(module.weight)
                first_conv = False
            else:
                candidates.add(module.weight)
            last_linear = None
        elif isinstance(module, nn.MultiheadAttention):
            candidates.update(p for p in module.parameters(recurse=False) if p.ndim == 2)
            attention_outputs.add(module.out_proj.weight)
        else:
            # Includes embeddings tied to a projection and custom parameter types.
            excluded.update(module.parameters(recurse=False))
    if not has_head and last_linear is not None and last_linear not in attention_outputs:
        excluded.add(last_linear)
    return candidates - excluded


def _orthogonalize(update, steps):
    # Keep the Gram matrix on the shorter axis. Use FP32 on CPU and on GPUs
    # without native BF16. Never normalize the momentum buffer in place.
    matrix = update.flatten(1)
    transpose = matrix.size(0) > matrix.size(1)
    if transpose:
        matrix = matrix.T
    if matrix.is_cuda and torch.cuda.get_device_capability(matrix.device)[0] >= 8:
        matrix = matrix.bfloat16()
    elif matrix.dtype != torch.float64:
        matrix = matrix.float()
    matrix = matrix / matrix.norm().clamp_min(1e-7)
    for _ in range(steps):
        gram = matrix @ matrix.T
        polynomial = torch.addmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
        matrix = torch.addmm(matrix, polynomial, matrix, beta=3.4445)
    return matrix.T if transpose else matrix


class MuonAdamW(Optimizer):
    """Apply Muon and AdamW under one scheduler-visible base learning rate.

    Pass a module for automatic routing (the JimmyModel default). Plain parameter
    iterables only expose shapes, so all matrices and higher-rank tensors use
    Muon. Explicit groups can set use_muon=True or False. For a single group
    with custom routing, supply a boolean muon_mask aligned with its params.
    """

    @staticmethod
    def parametersForModel(model):
        hidden = _hiddenWeights(model)
        params = list(model.parameters())
        return [dict(params=params, muon_mask=[p in hidden for p in params])]

    def __init__(self, params, lr: float = 1e-3, weight_decay: float = 0.01,
                 momentum: float = 0.95, nesterov: bool = True, ns_steps: int = 5,
                 adjust_lr_fn: Literal["match_rms_adamw", "original"] = "match_rms_adamw",
                 muon_lr_scale: float = 1.0, adamw_lr_scale: float = 1.0,
                 betas: tuple = (0.9, 0.999), eps: float = 1e-8):
        if isinstance(params, nn.Module):
            params = self.parametersForModel(params)
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum,
                                     nesterov=nesterov, ns_steps=ns_steps, adjust_lr_fn=adjust_lr_fn,
                                     muon_lr_scale=muon_lr_scale, adamw_lr_scale=adamw_lr_scale,
                                     betas=betas, eps=eps))

    def add_param_group(self, param_group):
        group = {**self.defaults, **param_group}
        for key in ("lr", "weight_decay", "muon_lr_scale", "adamw_lr_scale"):
            if not 0 <= group[key] < math.inf:
                raise ValueError(f"{key} must be finite and nonnegative")
        if not 0 < group["eps"] < math.inf:
            raise ValueError("eps must be finite and positive")
        if not 0 <= group["momentum"] < 1 or len(group["betas"]) != 2 or not all(
                0 <= beta < 1 for beta in group["betas"]):
            raise ValueError("momentum and both betas must be in [0, 1)")
        if type(group["nesterov"]) is not bool:
            raise ValueError("nesterov must be a boolean")
        if type(group["ns_steps"]) is not int or not 1 <= group["ns_steps"] < 100:
            raise ValueError("ns_steps must be an integer from 1 to 99")
        if group["adjust_lr_fn"] not in ("match_rms_adamw", "original"):
            raise ValueError("Unknown adjust_lr_fn")
        params = group["params"]
        if isinstance(params, set):
            raise TypeError("Parameters must have a deterministic order")
        params = group["params"] = [params] if isinstance(params, torch.Tensor) else list(params)
        mask = group.get("muon_mask")
        if "use_muon" in group:
            if mask is not None:
                raise ValueError("Choose either use_muon or muon_mask")
            mask = [group.pop("use_muon")] * len(params)
        if mask is None:
            mask = [p.ndim >= 2 for p in params]
        if len(mask) != len(params) or any(type(flag) is not bool for flag in mask):
            raise ValueError("muon_mask must supply one boolean per parameter")
        if len(set(params)) != len(params):
            raise ValueError("Duplicate optimizer parameter")
        for p, use_muon in zip(params, mask):
            if use_muon and (p.ndim < 2 or not p.is_floating_point() or not p.numel()):
                raise ValueError("Muon requires nonempty real matrices or convolution kernels")
        group["muon_mask"] = list(mask)
        super().add_param_group(group)

    def _muonStep(self, p, group):
        state = self.state[p]
        if not state:
            state["momentum_buffer"] = torch.zeros_like(p)
        momentum = group["momentum"]
        buf = state["momentum_buffer"].lerp_(p.grad, 1 - momentum)
        direction = p.grad.lerp(buf, momentum) if group["nesterov"] else buf
        update = _orthogonalize(direction, group["ns_steps"])
        rows, cols = update.shape
        if group["adjust_lr_fn"] == "match_rms_adamw":
            scale = 0.2 * math.sqrt(max(rows, cols))
        else:
            scale = math.sqrt(max(1, rows / cols))
        lr = group["lr"] * group["muon_lr_scale"]
        p.mul_(1 - lr * group["weight_decay"])
        p.add_(update.reshape_as(p), alpha=-lr * scale)

    def _adamwStep(self, params, group):
        # Use PyTorch's functional implementation so both algorithms share
        # Optimizer.state, zero_grad, AMP overflow checks and serialization.
        states = []
        for p in params:
            state = self.state[p]
            if not state:
                state.update(step=torch.zeros((), device="cpu"), exp_avg=torch.zeros_like(p),
                             exp_avg_sq=torch.zeros_like(p))
            states.append(state)
        beta1, beta2 = group["betas"]
        adamw(params, [p.grad for p in params], [s["exp_avg"] for s in states],
              [s["exp_avg_sq"] for s in states], [], [s["step"] for s in states],
              amsgrad=False, beta1=float(beta1), beta2=float(beta2),
              lr=group["lr"] * group["adamw_lr_scale"], weight_decay=group["weight_decay"],
              eps=group["eps"], maximize=False, has_complex=any(p.is_complex() for p in params))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if any(p.grad is not None and p.grad.is_sparse for group in self.param_groups for p in group["params"]):
            raise RuntimeError("MuonAdamW requires dense gradients")
        for group in self.param_groups:
            auxiliary = []
            for p, use_muon in zip(group["params"], group["muon_mask"]):
                if p.grad is None:
                    continue
                if use_muon:
                    self._muonStep(p, group)
                else:
                    auxiliary.append(p)
            if auxiliary:
                self._adamwStep(auxiliary, group)
        return loss
