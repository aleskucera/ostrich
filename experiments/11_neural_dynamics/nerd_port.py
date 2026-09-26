# Ported from NVlabs/neural-robot-dynamics (https://github.com/NVlabs/neural-robot-dynamics),
# utils/running_mean_std.py and models/{base_models,models}.py.
# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. Licensed under the Apache License, Version 2.0.
# Changes: trimmed to the deterministic MLP path used by train/cfg/Ant/mlp.yaml
# (no RNN/transformer, no distributions); input keys and sizes passed explicitly.
"""NeRD's normalizer and MLP model (Ant mlp.yaml configuration by default)."""
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn


class RunningMeanStd:
    """Running mean and variance, parallel algorithm (NeRD utils/running_mean_std.py)."""

    def __init__(self, epsilon: float = 1e-4, shape: Tuple[int, ...] = (), device="cpu"):
        self.mean = torch.zeros(shape, dtype=torch.float32, device=device)
        self.var = torch.ones(shape, dtype=torch.float32, device=device)
        self.count = epsilon

    @torch.no_grad()
    def update(self, arr: torch.Tensor):
        """arr (B, dim): statistics over the batch dimension."""
        batch_mean = arr.mean(0)
        batch_var = arr.var(0, unbiased=False)
        self.update_from_moments(batch_mean, batch_var, arr.shape[0])

    def update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot
        m_2 = self.var * self.count + batch_var * batch_count + delta.square() * self.count * batch_count / tot
        self.mean, self.var, self.count = new_mean, m_2 / tot, tot

    def normalize(self, arr: torch.Tensor, un_norm: bool = False) -> torch.Tensor:
        if not un_norm:
            return (arr - self.mean) / torch.sqrt(self.var + 1e-5)
        return arr * torch.sqrt(self.var + 1e-5) + self.mean

    def state_dict(self):
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, d):
        self.mean, self.var, self.count = d["mean"], d["var"], d["count"]


def mlp_base(in_features: int, layer_sizes: List[int], activation=nn.ReLU, layernorm=False) -> Tuple[nn.Module, int]:
    """NeRD MLPBase: Linear + activation (+ LayerNorm) per layer."""
    modules = []
    for size in layer_sizes:
        modules += [nn.Linear(in_features, size), activation()]
        if layernorm:
            modules.append(nn.LayerNorm(size))
        in_features = size
    return nn.Sequential(*modules), in_features


class NeRDMLP(nn.Module):
    """NeRD ModelMixedInput with a low-dim MLP encoder and MLPDeterministic head.

    forward(inputs) takes the RAW input dict, normalizes each key with its own
    statistics, concatenates them in `input_keys` order, and returns the
    UN-normalized prediction (NeRD normalize_input / normalize_output = True).
    """

    def __init__(self, input_dims: Dict[str, int], input_keys: List[str], output_dim: int,
                 encoder_sizes=(512, 256, 128), head_sizes=(64,), device="cpu"):
        super().__init__()
        self.input_keys = list(input_keys)
        self.encoder, feat = mlp_base(sum(input_dims[k] for k in self.input_keys), list(encoder_sizes))
        head, feat = mlp_base(feat, list(head_sizes))
        self.head = nn.Sequential(head, nn.Linear(feat, output_dim))
        self.input_rms = {k: RunningMeanStd(shape=(input_dims[k],), device=device) for k in self.input_keys}
        self.output_rms = RunningMeanStd(shape=(output_dim,), device=device)
        self.to(device)

    def normalized_output(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        x = torch.cat([self.input_rms[k].normalize(inputs[k]) for k in self.input_keys], -1)
        return self.head(self.encoder(x))

    def forward(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.output_rms.normalize(self.normalized_output(inputs), un_norm=True)

    def loss(self, inputs, target):
        """NeRD VanillaTrainer loss: MSE in std-normalized target space (the mean
        cancels between prediction and target, so this equals MSE(pred*w, target*w))."""
        w = 1.0 / torch.sqrt(self.output_rms.var + 1e-5)
        return ((self.forward(inputs) - target) * w).square().mean()

    def rms_state(self):
        return {"input": {k: v.state_dict() for k, v in self.input_rms.items()}, "output": self.output_rms.state_dict()}
