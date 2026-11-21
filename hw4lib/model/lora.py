"""Low-rank adaptation of P1 attention projections."""
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    """Frozen linear projection plus (alpha / rank) B A dropout(x).

    A has shape (rank, in_features), B has shape (out_features, rank).
    Initialize B to zero so inserting LoRA leaves predictions unchanged.
    """
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError("base must be nn.Linear")
        if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
            raise ValueError("rank must be a positive integer")
        if not math.isfinite(alpha) or alpha <= 0 or not 0 <= dropout < 1:
            raise ValueError("Require positive alpha and 0 <= dropout < 1")
        self.base, self.rank, self.alpha = base, rank, float(alpha)
        self.dropout = nn.Dropout(dropout)
        # TODO: Create trainable A and B on the base weight's device and dtype.
        # Initialize A, zero B, and freeze the original projection.
        # Create A and B on same device and dtype as base.weight
        self.lora_A = nn.Parameter(
            torch.empty(rank, base.in_features,
                        device=base.weight.device,
                        dtype=base.weight.dtype)
        )

        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, rank,
                        device=base.weight.device,
                        dtype=base.weight.dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        for param in self.base.parameters():
            param.requires_grad = False

    def forward(self, x):
        # TODO: Add the scaled low-rank update to the original linear output.
        output = self.base(x)
        lora_output = self.dropout(x) @ self.lora_A.T
        lora_output = lora_output @ self.lora_B.T
        return output + (self.alpha / self.rank) * lora_output


def inject_lora(model, *, rank, alpha, dropout, targets=("q_proj", "v_proj")):
    """Replace named projection leaves, then freeze all non-adapter parameters.

    Return the replaced module paths. Validate before mutating the model.
    """
    if any(isinstance(m, LoRALinear) for m in model.modules()):
        raise ValueError("LoRA is already installed")
    # TODO: Find nn.Linear leaves whose names match targets; reject any unmatched target.
    # Build replacements before modifying the model. Freeze base parameters.
    replacements = {}
    matched = set()

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            for target in targets:
                if name.endswith(target):
                    replacements[name] = LoRALinear(
                        module, rank, alpha, dropout
                    )
                    matched.add(target)
    missing = set(targets) - matched
    if missing:
        raise ValueError(f"No layers found for targets: {missing}")
    for name, replacement in replacements.items():
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, replacement)
    for name, param in model.named_parameters():
        param.requires_grad = "lora_A" in name or "lora_B" in name

    return list(replacements.keys())


def _adapter_config(model):
    return {name: {"rank": module.rank, "alpha": module.alpha,
                   "dropout": module.dropout.p,
                   "in_features": module.base.in_features,
                   "out_features": module.base.out_features}
            for name, module in model.named_modules() if isinstance(module, LoRALinear)}

def save_adapter(model, path: Path, metadata: dict, *, reuse=False) -> None:
    """Save current adapter tensors; reuse=True retains the previous file in history."""
    from time import time_ns
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()
             if name.endswith((".lora_A", ".lora_B"))}
    if reuse and Path(path).exists():
        history = Path(path).parent / "adapter-history" / str(time_ns())
        history.mkdir(parents=True)
        Path(path).replace(history / Path(path).name)
    with Path(path).open("xb") as file:
        torch.save({
            "submission_tracking": {
                "version": 1,
                "wandb_ref": getattr(
                    model.module if hasattr(model, "module") else model,
                    "_submission_wandb_ref",
                    None,
                ),
            },
            "config": _adapter_config(model), "state_dict": state,
                    "metadata": metadata}, file)


def load_adapter(model, path: Path, *, base_checkpoint=None) -> dict:
    """Load adapter tensors onto the P1 model with LoRA installed."""
    tracked_model = model.module if hasattr(model, "module") else model
    tracked_model._submission_wandb_ref = None
    payload = torch.load(path, map_location="cpu", weights_only=True)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith((".lora_A", ".lora_B")):
                parameter.copy_(payload["state_dict"][name].to(parameter))
    tracking = payload.get("submission_tracking", {})
    tracked_model._submission_wandb_ref = (
        tracking.get("wandb_ref")
        if isinstance(tracking, dict)
        else None
    )
    return payload.get("metadata", {})
