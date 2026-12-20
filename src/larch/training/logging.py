from collections import defaultdict
import math

import torch
import torch.nn as nn

## This is messy and should be fixed later...
from larch.optim.lars import STAT_KEYS

## A simply logging utility
def log_scalar(writer, metrics, name, value, step):
    if writer is not None:
        writer.add_scalar(name, value, step)
    metrics[name].append(value)

## Some diagnostic functions
@torch.no_grad()
def log_grad_norm(module, tag, writer, iteration):
    if writer is None: return
    device = next(module.parameters()).device
    total = torch.zeros((), device=device)
    for name, p in module.named_parameters():
        if p.grad is None:
            continue
        total += p.grad.pow(2).sum()

    grad_norm = total.sqrt().item()
    writer.add_scalar(f'grads/{tag}/sqrt_sum_grad_l2', grad_norm, iteration)
    return

@torch.no_grad()
def log_grad_rms(module, tag, writer, iteration):
    if writer is None: return

    device = next(module.parameters()).device
    total = torch.zeros((), device=device)
    count = 0
    for name, p in module.named_parameters():
        if p.grad is None:
            continue
        total += p.grad.pow(2).sum()
        count += p.grad.numel()

    if count == 0: return
    mean_rms = (total / count).sqrt().item()
    writer.add_scalar(f'grads/{tag}/mean_grad_rms', mean_rms, iteration)
    return

@torch.no_grad()
def log_grad_over_wgt(module, tag, writer, iteration, eps=1e-12):
    if writer is None: return
    device = next(module.parameters()).device
    g2 = torch.zeros((), device=device)
    w2 = torch.zeros((), device=device)
    
    for name, p in module.named_parameters():
        if p.grad is None:
            continue
        g2 += p.grad.pow(2).sum()
        w2 += p.data.pow(2).sum()
        

    ratio = (g2.sqrt() / (w2.sqrt() + eps)).item()
    writer.add_scalar(f'grads/{tag}/sum_grad_over_wgt', ratio, iteration)
    return

@torch.no_grad()
def log_weight_norm(module, tag, writer, iteration):
    if writer is None: return
    device = next(module.parameters()).device
    total = torch.zeros((), device=device)
    count = 0
    for name, p in module.named_parameters():
        if not p.requires_grad:
            continue
        total += p.pow(2).sum()
        count += p.numel()

    if count == 0: return

    # global weight L2 norm and element-weighted RMS
    weight_l2 = total.sqrt().item()
    weight_rms = (total / count).sqrt().item()
    writer.add_scalar(f'weights/{tag}/l2', weight_l2, iteration)
    writer.add_scalar(f'weights/{tag}/rms', weight_rms, iteration)


## Magic function to deal with the uninitialised gammas in BNs at the end of a residual  block
def _get_residual_gamma_ids(module):
    get = getattr(module, "residual_gammas", None)
    return {id(p) for p in get()} if callable(get) else set()

def param_fields(optimizer, modules):
    """Return {id(p): fields} for every trainable parameter in `modules`.

    group:    optimizer param-group name, e.g. "lars", "omit"
    layer:    top-level child for tags in `split` (e.g. "layer2"), otherwise the tag (e.g. "proj")
    category: "<kind>/<role>", e.g. "conv/weight", "norm/gamma", "norm/gamma_residual"
    """
    group_of = {id(p): g.get("group_name", str(i))
                for i, g in enumerate(optimizer.param_groups) for p in g["params"]}
    fields = {}
    for tag, module in modules.items():
        residual = _get_residual_gamma_ids(module)
        for module_name, owner in module.named_modules():
            cls = type(owner).__name__
            if isinstance(owner, nn.modules.batchnorm._BatchNorm) or "Norm" in cls:
                kind = "norm"
            elif isinstance(owner, nn.modules.conv._ConvNd) or "Convolution" in cls:
                kind = "conv"
            elif isinstance(owner, nn.Linear):
                kind = "linear"
            else:
                kind = cls.lower()
            layer = (module_name.split(".")[0] or tag) if tag == "encoder" else tag

            for param_name, p in owner.named_parameters(recurse=False):
                if not p.requires_grad:
                    continue
                if kind == "norm":
                    role = ("gamma_residual" if id(p) in residual
                            else {"weight": "gamma", "bias": "beta"}.get(param_name, param_name))
                elif param_name == "kernel":  # MinkowskiEngine conv weights
                    role = "weight"
                else:
                    role = param_name
                fields[id(p)] = dict(param=p, group=group_of.get(id(p), "none"),
                                     layer=layer, category=f"{kind}/{role}")
    return fields


VIEWS = (
    ("by_layer",    ("layer", "category"), True),   # e.g. by_layer/layer2/norm/gamma
    ("by_layer",    ("layer", "group"),    True),   # e.g. by_layer/layer2/omit
    ("by_category", ("category",),         False),  # e.g. by_category/norm/gamma
    ("by_group",    ("group",),            False),  # e.g. by_group/lars
)

# Metrics also logged in the restricted view per-layer/category view (by_layer/<layer>/<category>).
# Everything else appears only in the coarse views. 
#   l2_over_init               -> which layer's norm is growing (head/final runs away first)
#   relative_step_interval_max -> where sudden step jumps start (early instability warning)
#   adam_surprise_interval_max -> which Adam tensors spike (e.g. layer-4 betas before GeM)
RESTRICTED_VIEW_METRICS = {"l2_over_init", "relative_step_interval_max", "adam_surprise_interval_max"}

MEDIAN_METRICS = ("relative_step", "decay_ratio", "adam_step_rms", "abs_step")

## This is looging for spikes
MAX_METRICS = ("adam_step_max",)

def view_keys(f):
    return [(f"{view}/" + "/".join(f[k] for k in keys), restricted) for view, keys, restricted in VIEWS]

BN_QUANTILES = (("min", 0.0), ("p1", 0.01), ("p10", 0.1), ("p50", 0.5),
                ("p90", 0.9), ("p99", 0.99), ("max", 1.0))
BN_CATEGORIES = {"norm/gamma": "gamma", "norm/beta": "beta",
                 "norm/gamma_residual": "gamma_residual"}

@torch.no_grad()
def log_weight_norms(optimizer, modules, writer, iteration, near_zero_gamma=0.05):
    if writer is None: return

    ## Assemble a list of groupings that each parameter belongs to
    fields = list(param_fields(optimizer, modules).values())

    ## Get weight information for each parameter
    rows = []
    for f in fields:
        p = f["param"].detach().float()
        rows.append(torch.stack([p.pow(2).sum(), (p < 0).sum().float(),
                                 (p.abs() < near_zero_gamma).sum().float()]))
    rows = torch.stack(rows).double().cpu().tolist()

    ## Sum over parameters for each group
    sq = defaultdict(float)
    gamma = defaultdict(lambda: [0, 0, 0])  # negative, near zero, total
    bn_vals = defaultdict(list)   # key -> list of flattened parameter tensors
    for f, (sq_norm, neg, near) in zip(fields, rows):
        for key,_ in view_keys(f):
            sq[key] += sq_norm
            
        if f["category"] == "norm/gamma":
            for bn_key in (f"bn/{f['layer']}", "bn"):
                c = gamma[bn_key]
                c[0] += neg
                c[1] += near
                c[2] += f["param"].numel()

        name = BN_CATEGORIES.get(f["category"])
        if name is not None:
            v = f["param"].detach().float().flatten()
            bn_vals[f"bn/{f['layer']}/{name}"].append(v)   # per layer
            bn_vals[f"bn/{name}"].append(v)                # whole network
            
    ## Save information
    for key, v in sq.items():
        ## L2 norm of all parameters in this view: sqrt(sum of ||w||^2 over every tensor in it)
        ## Kind of redundant with l2_over_init for LARS logging
        writer.add_scalar(f"wgt_{key}", math.sqrt(v), iteration)
    for bn_key, (neg, near, n) in gamma.items():
        ## Fraction of BN gamma entries that are negative (excluding residual gammas)
        writer.add_scalar(f"{bn_key}/frac_gamma_negative", neg / n, iteration)
        ## Fraction of ordinary BN gamma entries with |gamma| < near_zero_gamma (excluding residual gammas)
        ## A rising value means channels are being switched off, which can indicate scale drift
        writer.add_scalar(f"{bn_key}/frac_gamma_near_zero", near / n, iteration)

    if bn_vals:
        keys = list(bn_vals)
        q = torch.tensor([p for _, p in BN_QUANTILES])
        # One quantile vector per key, stacked so there is a single GPU->CPU transfer.
        out = torch.stack([torch.quantile(torch.cat(bn_vals[k]), q.to(bn_vals[k][0].device))
                           for k in keys]).cpu().tolist()
        for k, row in zip(keys, out):
            for (qname, _), val in zip(BN_QUANTILES, row):
                # Distribution over channels of this BN parameter type in this layer.
                writer.add_scalar(f"{k}/{qname}", val, iteration)

HEAD_ROW_Q = (("p50", 0.5), ("p99", 0.99), ("max", 1.0))                
@torch.no_grad()                
def log_head_weights(head, writer, iteration, spectral=False):
    """
    head: the projector module (unwrap DDP first, e.g. model.module.projector).
    Logs per-Linear Frobenius norm and output-row norm quantiles.
    With spectral=True, also logs the top singular value and stable rank.
    """
    if writer is None: return

    linears = [m for m in head.modules() if isinstance(m, torch.nn.Linear)]
    q = torch.tensor([p for _, p in HEAD_ROW_Q])

    stats = []
    for lin in linears:
        w = lin.weight.detach().float()            # (out, in)
        rn = w.norm(dim=1)                         # one norm per output unit
        s = [w.norm(), *torch.quantile(rn, q.to(rn.device))]
        if spectral:
            s.append(torch.linalg.matrix_norm(w, ord=2))
        stats.append(torch.stack(s))
    out = torch.stack(stats).cpu().tolist()        # single GPU->CPU transfer

    for i, row in enumerate(out):
        name = "final" if i == len(linears) - 1 else f"lin{i}"
        fro, rows, rest = row[0], row[1:1 + len(HEAD_ROW_Q)], row[1 + len(HEAD_ROW_Q):]
        writer.add_scalar(f"head/{name}/fro", fro, iteration)
        for (qn, _), v in zip(HEAD_ROW_Q, rows):
            writer.add_scalar(f"head/{name}/row_{qn}", v, iteration)
        writer.add_scalar(f"head/{name}/row_max_over_p50", rows[-1] / rows[0], iteration)
        if spectral:
            sig = rest[0]
            writer.add_scalar(f"head/{name}/sigma_max", sig, iteration)
            # Effective number of directions carrying the weight's energy
            writer.add_scalar(f"head/{name}/stable_rank", fro**2 / sig**2, iteration)
            
@torch.no_grad()
def log_lars_diagnostics(optimizer, modules, writer, global_iter):
    """Log LARS diagnostics aggregated under each view in VIEWS.

    Call on rank 0 after optimizer.step() and before scheduler.step(), with
    optimizer.collect_stats set to True for that step. Interval maxima cover
    every step since the previous call; snapshot stats cover the latest step only.
    """
    
    if writer is None: return

    def put(key, metric, value):
        k, restricted = key
        if not restricted or metric in RESTRICTED_VIEW_METRICS:
            writer.add_scalar(f"lars_{k}/{metric}", value, global_iter)
    
    ## Assemble a list of groupings that each parameter belongs to
    fields = param_fields(optimizer, modules)
    unlabelled = dict(group="unknown", layer="unlabelled", category="unlabelled")

    # Interval maxima: one GPU->CPU transfer for everything.
    interval = optimizer.pop_interval_max()
    if interval:
        pids = list(interval)
        values = torch.stack([interval[pid] for pid in pids]).float().cpu()
        interval_max = defaultdict(lambda: torch.zeros(3))
        for pid, v in zip(pids, values):
            for key in view_keys(fields.get(pid, unlabelled)):
                interval_max[key] = torch.maximum(interval_max[key], v)
        for key, (rel_max, grad_max, surprise_max) in interval_max.items():
            ## Largest single-tensor relative step, lr * ||momentum buffer|| / ||w||
            ## For LARS, should be ~lr * trust_coef * momentum amplification
            ## Non-LARS should be more sensitive to the raw gradient
            put(key, "relative_step_interval_max", rel_max.item())
            ## Largest single-tensor raw gradient norm (before decay and LARS scaling) since last log
            put(key, "grad_norm_interval_max", grad_max.item())

            ## This only gets a value for adam parameters
            if surprise_max > 0:
                put(key, "adam_surprise_interval_max", surprise_max.item())
            
    # Snapshot medians from the most recent step.
    snapshot = defaultdict(lambda: defaultdict(list))
    totals = defaultdict(lambda: [0.0, 0.0, 0.0, 0])  # sq, init_sq, pre_sq, fallback count

    entries = list(optimizer.last_stats.values())
    if entries:
        pids = [pid for ids, _ in entries for pid in ids]
        rows = torch.cat([t for _, t in entries]).cpu().tolist()  # one GPU->CPU transfer
        c = {k: i for i, k in enumerate(STAT_KEYS)}

        snapshot = defaultdict(lambda: defaultdict(list))
        totals = defaultdict(lambda: [0.0, 0.0, 0])  # sq, init_sq, fallback count
        for pid, row in zip(pids, rows):
            for key in view_keys(fields.get(pid, unlabelled)):
                for q in MEDIAN_METRICS + MAX_METRICS:
                    if math.isfinite(row[c[q]]):  # NaN = not applicable (e.g. Adam stats on LARS)
                        snapshot[key][q].append(row[c[q]])
                t = totals[key]
                t[0] += row[c["sq"]]
                t[1] += row[c["init_sq"]]
                t[2] += int(row[c["fallback"]])

        for key, (sq, init_sq, n_fallback) in totals.items():
            if init_sq > 0:  # all-zero-init views have no ratio
                put(key, "l2_over_init", math.sqrt(sq / init_sq))
            put(key, "fallback_count", n_fallback)  # must be 0 after the first few steps

        for key, quantities in snapshot.items():
            for q, vals in quantities.items():
                if q in MAX_METRICS:
                    put(key, f"{q}_max", max(vals))
                else:
                    put(key, f"{q}_median", torch.tensor(vals, dtype=torch.float64).median().item())

    for gi, g in enumerate(optimizer.param_groups):
        writer.add_scalar(f"lars_by_group/{g.get('group_name', gi)}/lr", g["lr"], global_iter)
        
