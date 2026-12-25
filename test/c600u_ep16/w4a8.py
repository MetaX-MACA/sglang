"""CPU reproduction of DeepSeek V4 Flash inference/model.py Expert and kernel.py act_quant.
Uses the V4.1 checkpoint, UE8M0 scales and the deployment-specific shared weight reblock.
For accuracy only. The pre-integration MXMesh + DeepGEMM runner is the speed baseline."""

from pathlib import Path
from safetensors import safe_open
import json
import os

p = Path(os.environ["MODEL_PATH"])
d = json.load(open(p / "model.safetensors.index.json"))["weight_map"]

import torch

config = json.load(open(p / "config.json"))
cfg = config["text_config"]
assert config["quantization_config"]["scale_fmt"] == "ue8m0"
assert config["quantization_config"]["expert_dtype"] == "fp4"
lim = cfg["swiglu_limit"]
alpha = cfg["routed_scaling_factor"]
v = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
v = torch.cat([v, -v])
u = torch.arange(256)
table = torch.stack([v[u & 15], v[u >> 4]], dim=-1)


def get(k):
    with safe_open(p / d[k], framework="pt", device="cpu") as f:
        return f.get_tensor(k)


def mat(layer, expert, proj):
    k = f"layers.{layer}.ffn.experts.{expert}.w{proj}."
    w = get(k + "weight").view(torch.uint8)
    s = get(k + "scale").view(torch.uint8).float()
    return (
        torch.from_numpy(np.take(table.numpy(), w.numpy(), axis=0, mode="clip")).view(
            *s.shape, 32
        )
        * torch.exp2(s - 127).unsqueeze(-1)
    ).flatten(1)


def bf(x):
    return x.bfloat16().float()


def fp(x):
    a = x.reshape(-1, 128)
    s = torch.exp2(
        torch.ceil(torch.log2(a.abs().amax(1, keepdim=True).clamp_min(1e-4) / 448))
    )
    return ((a / s).to(torch.float8_e4m3fn).float() * s).view_as(x)


import numpy as np


def shared_matrix(l, proj):
    name = f"layers.{l}.ffn.shared_experts.w{proj}."
    raw = get(name + "weight").float()
    h, k = raw.shape
    s = torch.exp2(get(name + "scale").view(torch.uint8).float() - 127)
    x = (raw.view(h // 32, 32, k // 32, 32) * s[:, None, :, None]).view(
        h // 128, 128, k // 128, 128
    )
    sc = torch.exp2(
        torch.ceil(
            torch.log2(x.abs().amax((1, 3), keepdim=True).clamp_min(1.0e-4) / 448)
        )
    )
    return ((x / sc).to(torch.float8_e4m3fn).float() * sc).view(h, k)


def activation(x, w1, w3, scale):
    g = bf(x @ w1.T).clamp(max=lim)
    u = bf(x @ w3.T).clamp(-lim, lim)
    return fp(bf(g / (1 + (-g).exp()) * u * scale))


def layer(l, x):
    raw = x.flatten(0, 1).float()
    prefix = f"layers.{l}.ffn.gate."
    scores = torch.nn.functional.softplus(raw @ get(prefix + "weight").float().T).sqrt()
    ids = (scores + get(prefix + "bias").float()).topk(6, dim=-1).indices
    weight = scores.gather(1, ids)
    weight = weight / weight.sum(1, keepdim=True)
    q = fp(raw)
    sh = activation(q, shared_matrix(l, 1), shared_matrix(l, 3), 1.0)
    shared = bf(sh @ shared_matrix(l, 2).T)
    routed = torch.zeros_like(shared)
    for e in ids.unique().tolist():
        i, j = (ids == e).nonzero(as_tuple=True)
        z = activation(q[i], mat(l, e, 1), mat(l, e, 3), weight[i, j, None] * alpha)
        routed[i] += bf(z @ mat(l, e, 2).T)
    assert torch.isfinite(shared + routed).all()
    return bf(shared + routed).view_as(x)
