"""Task-agnostic training engine: centralized, local-only, FedAvg and FedProx.

The same functions drive the PSMA U-Net and the FLamby Fed-TCGA-BRCA Cox model,
which is what lets the smoke test validate the FL machinery separately from the
imaging pipeline.

FedAvg here runs in one process: each client trains a copy of the global model on
its own DataLoader and returns only a state_dict; the server averages state_dicts
weighted by client sample counts. Raw data never enters the aggregation step.
Moving to a real multi-machine deployment (Flower) changes transport, not maths.
"""
from __future__ import annotations

import copy
import time
from collections import OrderedDict
from typing import Callable

import torch
from torch import nn


def get_weights(model: nn.Module) -> "OrderedDict[str, torch.Tensor]":
    return OrderedDict((k, v.detach().cpu().clone()) for k, v in model.state_dict().items())


def weighted_average(states: list[dict], weights: list[float]) -> "OrderedDict[str, torch.Tensor]":
    total = float(sum(weights))
    out = OrderedDict()
    for k in states[0]:
        ref = states[0][k]
        if not torch.is_floating_point(ref):  # integer buffers (e.g. counters): take the first
            out[k] = ref.clone()
            continue
        acc = torch.zeros_like(ref, dtype=torch.float64)
        for s, w in zip(states, weights):
            acc += s[k].to(torch.float64) * (w / total)
        out[k] = acc.to(ref.dtype)
    return out


def train_local(model: nn.Module, loader, epochs: int, lr: float, loss_fn: Callable,
                device: str = "cpu", mu: float = 0.0, optimizer=None,
                counters: dict | None = None) -> int:
    """Train in place for `epochs`. mu > 0 adds the FedProx proximal term to the starting weights."""
    model.train()
    opt = optimizer or torch.optim.Adam(model.parameters(), lr=lr)
    anchor = [p.detach().clone() for p in model.parameters()] if mu > 0 else None
    seen, steps = 0, 0
    for _ in range(epochs):
        for batch in loader:
            x, y = batch[0].to(device), batch[1].to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            if anchor is not None:
                loss = loss + 0.5 * mu * sum(((p - a) ** 2).sum() for p, a in zip(model.parameters(), anchor))
            loss.backward()
            opt.step()
            seen += len(x)
            steps += 1
    if counters is not None:  # arms differ in data size, so compute spent is reported, not assumed
        counters["steps"] = counters.get("steps", 0) + steps
        counters["examples"] = counters.get("examples", 0) + seen
    return seen


def run_centralized(model_fn: Callable[[], nn.Module], loader, epochs: int, lr: float, loss_fn: Callable,
                    select_fn: Callable[[nn.Module], float] | None = None, device: str = "cpu",
                    log: Callable = print, tag: str = "",
                    counters: dict | None = None) -> tuple[dict, list[dict]]:
    """Single-dataset training (used for both 'centralized' and 'local-only' arms).

    Model selection: the epoch with the best `select_fn` score (validation Dice), else the last epoch.
    """
    model = model_fn().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_score, hist = get_weights(model), -float("inf"), []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        train_local(model, loader, 1, lr, loss_fn, device, optimizer=opt, counters=counters)
        score = select_fn(model) if select_fn else float(ep)
        hist.append({"step": ep, "val": score, "sec": time.time() - t0})
        if score >= best_score:
            best_score, best = score, get_weights(model)
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            log(f"    {tag} epoch {ep:3d}/{epochs}  val={score:.4f}")
    return best, hist


def run_fedavg(model_fn: Callable[[], nn.Module], client_loaders: dict, rounds: int, local_epochs: int,
               lr: float, loss_fn: Callable, select_fn: Callable[[nn.Module], float] | None = None,
               mu: float = 0.0, device: str = "cpu", log: Callable = print, tag: str = "",
               counters: dict | None = None) -> tuple[dict, list[dict]]:
    """FedAvg (mu=0) or FedProx (mu>0). Clients start each round from the global model with a fresh optimizer.

    Model selection uses `select_fn`, which should be a *federated* validation score
    (sample-weighted mean of the training clients' own validation sets).
    """
    global_model = model_fn().to(device)
    best, best_score, hist = get_weights(global_model), -float("inf"), []
    n_k = {c: len(dl.dataset) for c, dl in client_loaders.items()}
    for r in range(1, rounds + 1):
        t0 = time.time()
        states, weights = [], []
        g = get_weights(global_model)
        for c, dl in client_loaders.items():
            local = copy.deepcopy(global_model)
            local.load_state_dict(g)
            train_local(local, dl, local_epochs, lr, loss_fn, device, mu=mu, counters=counters)
            states.append(get_weights(local))   # <- the only thing a client sends
            weights.append(n_k[c])
        global_model.load_state_dict(weighted_average(states, weights))
        score = select_fn(global_model) if select_fn else float(r)
        hist.append({"step": r, "val": score, "sec": time.time() - t0})
        if score >= best_score:
            best_score, best = score, get_weights(global_model)
        if r == 1 or r % 10 == 0 or r == rounds:
            log(f"    {tag} round {r:3d}/{rounds}  val={score:.4f}")
    return best, hist
