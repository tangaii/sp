"""TADPOLE adaptation of the archived ABIDE Jacobian-guided spectral module."""
from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


LOSS_WEIGHTS = {
    "enhanced_ce": 1.0,
    "original_ce": 0.5,
    "full_off_difference": 0.25,
    "margin_gain": 0.002,
    "true_margin_protection": 0.001,
    "spectral_candidate": 0.00025,
    "complement_candidate": 0.00025,
    "residual_l2": 0.0005,
    "margin_temperature": 0.5,
}
SHARED_GRADIENT_CAP = 0.001
SHIFT_CAP = 0.75
CAM_RESIDUAL_CAP = 0.08
RIDGE = 1e-4


def top_two_route(logits: Tensor) -> Tuple[Tensor, Tensor]:
    """Select the native detached top-2 class indices for each patient."""
    route = logits.detach().argsort(dim=-1, descending=True, stable=True)[:, :2]
    return route[:, 0], route[:, 1]


def fixed_logits(head, cam: Tensor) -> Tensor:
    norm, linear, gelu, _ = head.mlp_head
    value = F.layer_norm(cam, norm.normalized_shape, norm.weight.detach(), norm.bias.detach(), norm.eps)
    value = F.linear(value, linear.weight.detach(), linear.bias.detach())
    value = F.gelu(value, approximate=gelu.approximate)
    return F.linear(value, head.classifier.weight.detach(), head.classifier.bias.detach())


def top_two_margin(logits: Tensor, top1: Tensor, top2: Tensor) -> Tensor:
    return logits.gather(1, top1[:, None]).squeeze(1) - logits.gather(1, top2[:, None]).squeeze(1)


def top_two_head_jacobian(head, cam: Tensor, top1: Tensor, top2: Tensor):
    with torch.enable_grad():
        leaf = cam.detach().requires_grad_()
        logits = fixed_logits(head, leaf)
        value = top_two_margin(logits, top1, top2)
        jacobian, = torch.autograd.grad(value.sum(), leaf)
    # Keep the Jacobian path to the caller's CAM while the fixed head stays detached.
    return value.detach() + ((cam - cam.detach()) * jacobian).sum(-1), jacobian.detach()


def split_jacobian(jacobian: Tensor, basis: Tensor):
    axes = basis.to(jacobian)
    coefficients = jacobian @ axes
    parallel = coefficients @ axes.T
    return coefficients, parallel, jacobian - parallel


def class_balanced(values: Tensor, labels: Tensor) -> Tensor:
    means = [values[labels == class_id].mean() for class_id in range(3)
             if bool((labels == class_id).any())]
    return torch.stack(means).mean() if means else values.new_zeros(())


def class_balanced_masked(values: Tensor, labels: Tensor, mask: Tensor) -> Tensor:
    means = []
    for class_id in range(3):
        selected = (labels == class_id) & mask
        if bool(selected.any()):
            means.append(values[selected].mean())
    return torch.stack(means).mean() if means else values.new_zeros(())


class JSL(nn.Module):
    """The ABIDE controller with TADPOLE dimensions and legal-row masking."""

    def __init__(self, spectrum: Dict[str, Tensor], allowed: Tensor):
        super().__init__()
        self.register_buffer("basis", spectrum["basis"].detach().double().clone())
        self.register_buffer("center", spectrum["center"].detach().double().clone())
        self.register_buffer("variance", spectrum["variance"].detach().double().clone())
        self.register_buffer("allowed", allowed.detach().bool().clone())
        width = 32
        self.token_encoder = nn.Sequential(nn.Linear(3, width), nn.GELU(), nn.LayerNorm(width))
        self.token_score = nn.Sequential(nn.Linear(width, 16), nn.GELU(), nn.Linear(16, 1))
        self.controller = nn.Sequential(nn.Linear(width + 6, 24), nn.GELU(), nn.Linear(24, 3))
        last = self.controller[-1]
        nn.init.normal_(last.weight, std=0.01)
        nn.init.zeros_(last.bias)
        with torch.no_grad():
            last.weight[0].zero_()
        self.register_buffer("ridge", torch.tensor(RIDGE))
        self.register_buffer("cam_fraction", torch.tensor(CAM_RESIDUAL_CAP))

    def forward(self, cam: Tensor, head, intervention: str = "full"):
        basis = self.basis.to(cam)
        center = self.center.to(cam)
        variance = self.variance.to(cam)
        z = (cam - center) @ basis
        white = z / (variance + 1e-8).sqrt()
        token_input = torch.stack((white, white.abs(), torch.log1p(white.square())), -1)
        tokens = self.token_encoder(token_input)
        weights = self.token_score(tokens).squeeze(-1).softmax(-1)
        summary = (tokens * weights.unsqueeze(-1)).sum(1)

        native_for_route = fixed_logits(head, cam.detach())
        top1, top2 = top_two_route(native_for_route)
        native_margin, jacobian = top_two_head_jacobian(head, cam, top1, top2)
        _, parallel, perp = split_jacobian(jacobian, basis)
        jp = parallel.norm(dim=-1)
        jq = perp.norm(dim=-1)
        cam_norm = cam.norm(dim=-1)
        scalars = torch.stack((native_margin.tanh(), native_margin.abs().log1p(),
                               (jp * self.cam_fraction * cam_norm).log1p(),
                               (jq * self.cam_fraction * cam_norm).log1p(),
                               white.mean(-1), white.abs().mean(-1)), -1)
        logits = self.controller(torch.cat((summary, scalars), -1))
        shift = SHIFT_CAP * logits[:, 0].tanh()
        trust = logits[:, 1].sigmoid()
        allocation = logits[:, 2].sigmoid()
        desired = trust * shift
        strength_parallel = desired * allocation
        strength_perp = desired * (1 - allocation)
        jp2 = parallel.square().sum(-1)
        jq2 = perp.square().sum(-1)
        raw_parallel = strength_parallel[:, None] * parallel / (jp2[:, None] + self.ridge)
        raw_perp = strength_perp[:, None] * perp / (jq2[:, None] + self.ridge)
        if intervention == "spectral_only":
            raw_perp = torch.zeros_like(raw_perp)
        elif intervention == "complement_only":
            raw_parallel = torch.zeros_like(raw_parallel)
        elif intervention == "residual_off":
            raw_parallel = torch.zeros_like(raw_parallel)
            raw_perp = torch.zeros_like(raw_perp)
        elif intervention != "full":
            raise ValueError(f"unknown JSL intervention {intervention}")
        allowed = self.allowed.to(device=cam.device)[:, None]
        raw_parallel = raw_parallel.masked_fill(~allowed, 0)
        raw_perp = raw_perp.masked_fill(~allowed, 0)
        raw = raw_parallel + raw_perp
        cap = float(self.cam_fraction) * cam_norm
        ratio = raw.norm(dim=-1) / cap.clamp_min(1e-8)
        scale = torch.tanh(ratio) / ratio.clamp_min(1e-8)
        scale = torch.where(ratio < 1e-6, torch.ones_like(scale), scale)
        delta_parallel = raw_parallel * scale[:, None]
        delta_perp = raw_perp * scale[:, None]
        delta = delta_parallel + delta_perp
        enhanced = cam + delta
        return enhanced, {
            "white": white, "tokens": tokens, "weights": weights, "summary": summary,
            "margin": native_margin, "jacobian": jacobian, "parallel": parallel, "perp": perp,
            "raw_parallel": raw_parallel, "raw_perp": raw_perp,
            "delta_parallel": delta_parallel, "delta_perp": delta_perp, "delta": delta,
            "shift": shift, "trust": trust, "allocation": allocation,
            "ratio": delta.norm(dim=-1) / cam_norm.clamp_min(1e-8),
            "cam_norm": cam_norm, "enhanced": enhanced,
            "top1": top1, "top2": top2,
        }


def true_class_margin(logits: Tensor, labels: Tensor) -> Tensor:
    true = logits.gather(1, labels[:, None]).squeeze(1)
    other = logits.clone()
    other.scatter_(1, labels[:, None], float("-inf"))
    return true - other.max(dim=1).values


def aligned_candidate_gain(native: Tensor, candidate: Tensor, labels: Tensor,
                           top1: Tensor, top2: Tensor):
    """Use true-class gains on native errors and historical Top-2 gains otherwise."""
    native_pair = top_two_margin(native, top1, top2)
    candidate_pair = top_two_margin(candidate, top1, top2)
    native_true = true_class_margin(native, labels)
    candidate_true = true_class_margin(candidate, labels)
    wrong = native.argmax(dim=1) != labels
    gain = torch.where(wrong, candidate_true - native_true,
                       candidate_pair - native_pair)
    return gain, wrong, native_pair, candidate_pair, native_true, candidate_true


def jsl_loss(head, cam: Tensor, enhanced: Tensor, details: Dict[str, Tensor], labels: Tensor,
             rows: Tensor):
    rows = rows.long()
    if rows.numel() == 0:
        zero = cam.sum() * 0.0
        return zero, {"legal_count": 0, "finite": True}
    y = labels.index_select(0, rows)
    native = fixed_logits(head, cam.index_select(0, rows))
    full = fixed_logits(head, enhanced.index_select(0, rows))
    top1 = details["top1"].index_select(0, rows)
    top2 = details["top2"].index_select(0, rows)
    spectral = fixed_logits(head, cam.index_select(0, rows) + details["delta_parallel"].index_select(0, rows))
    outside = fixed_logits(head, cam.index_select(0, rows) + details["delta_perp"].index_select(0, rows))
    ce_full = class_balanced(F.cross_entropy(full, y, reduction="none"), y)
    ce_off = class_balanced(F.cross_entropy(native, y, reduction="none"), y)
    gain, wrong, native_pair, full_pair, true_native, true_full = aligned_candidate_gain(
        native, full, y, top1, top2)
    spectral_gain, spectral_wrong, _, spectral_pair, _, spectral_true = aligned_candidate_gain(
        native, spectral, y, top1, top2)
    outside_gain, outside_wrong, _, outside_pair, _, outside_true = aligned_candidate_gain(
        native, outside, y, top1, top2)
    if not torch.equal(wrong, spectral_wrong) or not torch.equal(wrong, outside_wrong):
        raise RuntimeError("JSL candidate routing changed native-error membership")
    temperature = LOSS_WEIGHTS["margin_temperature"]
    originally_wrong = native.argmax(dim=1) != y
    originally_right = ~originally_wrong
    gain_loss = class_balanced_masked(F.softplus(-gain / temperature), y, originally_wrong)
    protect = class_balanced_masked(F.relu(true_native - true_full), y, originally_right)
    residual = details["ratio"].index_select(0, rows).square().mean()
    total = (LOSS_WEIGHTS["enhanced_ce"] * ce_full
             + LOSS_WEIGHTS["original_ce"] * ce_off
             + LOSS_WEIGHTS["full_off_difference"] * (ce_full - ce_off)
             + LOSS_WEIGHTS["margin_gain"] * gain_loss
             + LOSS_WEIGHTS["true_margin_protection"] * protect
             + LOSS_WEIGHTS["spectral_candidate"] * F.softplus(-spectral_gain / temperature).mean()
             + LOSS_WEIGHTS["complement_candidate"] * F.softplus(-outside_gain / temperature).mean()
             + LOSS_WEIGHTS["residual_l2"] * residual)
    diag = {
        "legal_count": int(rows.numel()), "ce_full": float(ce_full.detach()),
        "ce_off": float(ce_off.detach()), "gain": float(gain.mean().detach()),
        "spectral_gain": float(spectral_gain.mean().detach()),
        "outside_gain": float(outside_gain.mean().detach()),
        "residual": float(residual.detach()), "margin_gain_loss": float(gain_loss.detach()),
        "true_margin_protection": float(protect.detach()),
        "native_wrong_count": int(originally_wrong.sum()),
        "native_wrong_by_class": {
            str(class_id): int(((y == class_id) & originally_wrong).sum())
            for class_id in range(3)
        },
        "old_top2_gain_wrong_mean": float((full_pair - native_pair)[originally_wrong].mean().detach())
        if bool(originally_wrong.any()) else 0.0,
        "true_margin_gain_wrong_mean": float((true_full - true_native)[originally_wrong].mean().detach())
        if bool(originally_wrong.any()) else 0.0,
        "spectral_true_margin_gain_wrong_mean": float((spectral_true - true_native)[originally_wrong].mean().detach())
        if bool(originally_wrong.any()) else 0.0,
        "complement_true_margin_gain_wrong_mean": float((outside_true - true_native)[originally_wrong].mean().detach())
        if bool(originally_wrong.any()) else 0.0,
        "top_pair_counts": {f"{int(a)}-{int(b)}": int(((top1 == a) & (top2 == b)).sum())
                             for a in range(3) for b in range(3) if a != b},
    }
    if not torch.isfinite(total):
        raise FloatingPointError("non-finite TADPOLE JSL loss")
    return total, diag
