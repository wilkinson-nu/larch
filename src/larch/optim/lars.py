import torch
from math import cos, pi, sqrt, isclose

class LARS(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr,
        momentum=0.9,
        weight_decay=0.0,
        trust_coef=0.001,
        eps=1e-8,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            trust_coef=trust_coef,
            eps=eps,
            lars_exclude=False,
        )
        super().__init__(params, defaults)

        # Diagnostics from the most recent step.
        self.last_stats = {}
        # id(p) -> tensor([relative_step, grad_norm])
        self.interval_max = {}
        # group_idx -> (ids tuple, (P, 2) running max)
        self._imax = {}
        
    def _flush(self, ids, vals):
        for pid, row in zip(ids, vals.unbind(0)):
            prev = self.interval_max.get(pid)
            self.interval_max[pid] = row if prev is None else torch.maximum(prev, row)
        
    def pop_interval_max(self):
        for ids, vals in self._imax.values():
            self._flush(ids, vals)
        self._imax = {}
        out, self.interval_max = self.interval_max, {}
        return out        
        
    @torch.no_grad()
    def step(self):
        
        # Clear statistics from the previous step
        collect_stats = getattr(self, "collect_stats", False)
        self.last_stats = {}

        for gi, group in enumerate(self.param_groups):
            lr = group["lr"]
            momentum = group["momentum"]
            wd = group["weight_decay"]
            tc = group["trust_coef"]
            eps = group["eps"]
            lars_exclude = group.get("lars_exclude", False)
            use_adam = group.get("adam", False)

            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                self.last_stats[gi] = []
                continue
            grads = [p.grad for p in params]
            states = [self.state[p] for p in params]

            ## Only for the first step
            for p, s in zip(params, states):
                if "init_sq" not in s:
                    s["init_sq"] = p.detach().double().pow(2).sum()

            grad_norm = torch.stack(torch._foreach_norm(grads))
            weight_norm = torch.stack(torch._foreach_norm(params))
            trust_ratio = torch.ones_like(weight_norm)
            valid = None

            if use_adam:
                b1, b2 = group["adam_betas"]
                for p, s in zip(params, states):
                    if "exp_avg" not in s:
                        s["adam_t"] = 0
                        s["exp_avg"] = torch.zeros_like(p)
                        s["exp_avg_sq"] = torch.zeros_like(p)
                    s["adam_t"] += 1
                m = [s["exp_avg"] for s in states]
                v = [s["exp_avg_sq"] for s in states]
                bc1 = [1 - b1 ** s["adam_t"] for s in states]
                bc2 = [1 - b2 ** s["adam_t"] for s in states]
                torch._foreach_mul_(m, b1)
                torch._foreach_add_(m, grads, alpha=1 - b1)
                torch._foreach_mul_(v, b2)
                torch._foreach_addcmul_(v, grads, grads, value=1 - b2)
                denom = torch._foreach_div(v, bc2)
                torch._foreach_sqrt_(denom)
                torch._foreach_add_(denom, eps)
                bufs = torch._foreach_div(m, bc1)
                torch._foreach_div_(bufs, denom)

                ## Decoupled (AdamW) weight decay
                if wd != 0.0:
                    torch._foreach_mul_(params, 1 - lr * wd)
                    
            else: ## (LARS or SGD)

                ## Weight decay, BEFORE getting the update norm
                updates = torch._foreach_add(grads, params, alpha=wd) if wd != 0.0 else grads

                ## Init for the first step again
                for p, s in zip(params, states):
                    if "momentum_buffer" not in s:
                        s["momentum_buffer"] = torch.zeros_like(p)
                bufs = [s["momentum_buffer"] for s in states]
                torch._foreach_mul_(bufs, momentum)
                if lars_exclude:
                    torch._foreach_add_(bufs, updates)
                else:
                    ## Default to a trust ratio of 1 for zero-norm weights or updates,
                    ## allowing zero-initialized tensors to begin learning
                    update_norm = torch.stack(torch._foreach_norm(updates))
                    valid = (weight_norm > 0) & (update_norm > 0)
                    trust_ratio = torch.where(
                        valid, tc * weight_norm / (update_norm + eps), trust_ratio)
                    # per-tensor trust ratios stay on device: one fused kernel each
                    for b, u, q in zip(bufs, updates, trust_ratio.unbind()):
                        b.addcmul_(u, q)

            buf_norm = torch.stack(torch._foreach_norm(bufs))

            # Keep track of the maximum values between logging steps
            relative_step = torch.where(
                weight_norm > 0, lr * buf_norm / weight_norm.clamp_min(1e-12),
                torch.zeros_like(buf_norm))

            surprise = (torch.stack([(g.abs() / d).amax() for g, d in zip(grads, denom)])
                        if use_adam else torch.zeros_like(grad_norm))
            
            # Running interval max as one (P, 2) tensor per group
            current = torch.stack([relative_step, grad_norm, surprise], dim=1)
            ids = tuple(id(p) for p in params)
            prev = self._imax.get(gi)
            if prev is not None and prev[0] == ids:
                self._imax[gi] = (ids, torch.maximum(prev[1], current))
            else:
                if prev is not None:
                    self._flush(*prev)
                self._imax[gi] = (ids, current)

            # Needs the pre-update weights. The applied update is -lr * buf,
            # so a positive value means the step increases ||p||.
            if collect_stats:
                pre_sq = [p.double().pow(2).sum() for p in params]
                dots = torch.stack([torch.dot(b.flatten(), p.flatten())
                                    for b, p in zip(bufs, params)])
                radial_cos = -dots / (buf_norm * weight_norm).clamp_min(1e-12)

                if use_adam:
                    # adam_surprise_max: max over elements of |g| / (sqrt(v_hat) + eps).
                    #   The current gradient relative to its running RMS (Adam's second moment).
                    #   ~1    -> gradient is in line with its recent history (stationary)
                    #   >> 1  -> spike after a quiet stretch: v_hat has decayed, so Adam's step
                    #            will be oversized until v catches up (check adam_step_max -> ~3)
                    #   Capped at ~1/sqrt(1 - b2) (~31.6 for b2 = 0.999), because v_hat already
                    #   includes the current gradient. Values near the cap mean "maximally stale".
                    #   Persistent large values: raise b2 or eps. Logged as an interval max,
                    #   since spikes last only a few steps.
                    adam_extra = torch.stack([
                        torch.stack([b.abs().amax(),
                                     b.pow(2).mean().sqrt(),
                                     (g.abs() / d).amax()])
                        for g, d, b in zip(grads, denom, bufs)
                    ])

            ## Actually apply the update
            torch._foreach_add_(params, bufs, alpha=-lr)

            group_stats = []
            if collect_stats:
                post_sq = [p.double().pow(2).sum() for p in params]
                fallback = (~valid) if valid is not None else torch.zeros_like(weight_norm, dtype=torch.bool)
                decay_ratio = wd * weight_norm / grad_norm.clamp_min(1e-12)
                rel_nan = torch.where(weight_norm > 0, relative_step, float("nan"))

                nan = torch.full_like(weight_norm, float("nan"))
                if use_adam:
                    step_max, step_rms, surprise_max = adam_extra.unbind(1)
                    abs_step = lr * buf_norm
                else:
                    step_max = step_rms = surprise_max = abs_step = nan

                for k, (p, s) in enumerate(zip(params, states)):
                    group_stats.append((id(p), {
                        "weight_norm": weight_norm[k],
                        "grad_norm": grad_norm[k],
                        "relative_step": rel_nan[k],
                        "decay_ratio": decay_ratio[k],
                        "radial_cos": radial_cos[k],
                        "trust_ratio": trust_ratio[k],
                        "sq": post_sq[k],
                        "init_sq": s["init_sq"],
                        "pre_sq": pre_sq[k],
                        "fallback": fallback[k],
                        "adam_step_max": step_max[k],
                        "adam_step_rms": step_rms[k],
                        "adam_surprise_max": surprise_max[k],
                        "abs_step": abs_step[k],
                    }))
                    
            self.last_stats[gi] = group_stats

            
class LARS_WSDScheduler:
    """Linear warmup -> constant lr_max -> optional decay to lr_min at the end.

    decay_start_step=None or == total_steps: constant LR after warmup.
    decay_start_step=S < total_steps:        LR decays from step S to lr_min at total_steps.

    Only stable-phase checkpoints can be resumed. Branch a cooldown by
    resuming a stable checkpoint with decay_start set to its step count.

    Convention: call scheduler.step() AFTER optimizer.step().
    lr_max is the ALREADY-SCALED peak LR.
    """

    ## Options for how to decay the LR
    SHAPES = ("cosine", "linear", "1-sqrt")

    def __init__(
            self, optimizer,
            warmup_steps,
            total_steps,
            lr_max,
            lr_min=0.0,
            decay_start_step=None,
            shape="linear",
    ):
        if shape not in self.SHAPES:
            raise ValueError(f"unknown decay shape {shape!r}; expected one of {self.SHAPES}")
        if not 0 <= warmup_steps <= total_steps:
            raise ValueError(f"need 0 <= warmup_steps ({warmup_steps}) <= total_steps ({total_steps})")
        if decay_start_step is not None and not warmup_steps <= decay_start_step:
            raise ValueError(f"need warmup_steps ({warmup_steps}) <= decay_start_step ({decay_start_step})")

        self.optimizer = optimizer
        self.lr_max = lr_max
        self.lr_min = lr_min
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.decay_start_step = decay_start_step
        self.shape = shape
        self.step_count = 0

        ## Decide whether to apply decay logic in one place
        self.has_decay = decay_start_step is not None and decay_start_step < total_steps

        ## Initialise the LR
        self._set_lr(self._lr_at(0))
        
    def _lr_at(self, step):

        ## Warmup
        if step < self.warmup_steps:
            return self.lr_max * (step + 1) / self.warmup_steps

        ## Stable
        if not self.has_decay or step <= self.decay_start_step:
            return self.lr_max

        ## Decay
        t = min(1.0, (step - self.decay_start_step)/ (self.total_steps - self.decay_start_step))
        if self.shape == "cosine":
            f = 0.5 * (1.0 + cos(pi * t))
        elif self.shape == "linear":
            f = 1.0 - t
        else:  # "1-sqrt"
            f = 1.0 - sqrt(t)
        return self.lr_min + (self.lr_max - self.lr_min) * f

    ## Interactions with the optimizer
    def _set_lr(self, lr):
        for group in self.optimizer.param_groups:
            if group.get("adam", False):
                group["lr"] = group["adam_lr"] * lr / self.lr_max
            elif group.get("lars_exclude", False):
                group["lr"] = lr * group.get("lr_scale", 1.0)
            else:
                group["lr"] = lr

    def step(self):
        self.step_count += 1
        self._set_lr(self._lr_at(self.step_count))

    def get_last_lr(self):
        return [g["lr"] for g in self.optimizer.param_groups]

    ## Information for checkpointing
    def state_dict(self):
        return {
            "step_count": self.step_count,
            "warmup_steps": self.warmup_steps,
            "lr_max": self.lr_max,
            "decay_start_step": self.decay_start_step,
        }

    def load_state_dict(self, sd):
        step = sd["step_count"]
        if sd["decay_start_step"] is not None and step > sd["decay_start_step"]:
            raise ValueError(f"Cannot resume a checkpoint mid-decay")
        if sd["warmup_steps"] != self.warmup_steps:
            raise ValueError(f"Inconsistent warmup steps with checkpoint ({sd['warmup_steps']})")
        if not isclose(sd["lr_max"], self.lr_max, rel_tol=1e-6):
            raise ValueError(f"Inconsistent lr_max with checkpoint ({sd['lr_max']:.6g})")
        if self.decay_start_step is not None and step > self.decay_start_step:
            raise ValueError(f"Mismatch between decay start ({self.decay_start}) and checkpoint step decay_start ({step})")
        if step >= self.total_steps:
            raise ValueError(f"Checkpoint step ({step}) >= total_steps ({self.total_steps})")
        self.step_count = step
        self._set_lr(self._lr_at(step))


## Now superceded by the WSD scheduler
class LARS_CosineScheduler:
    """Linear warmup from ~0 to lr_max over warmup_steps, then cosine decay
    to lr_min over the remaining (total_steps - warmup_steps) steps.

    Convention: call scheduler.step() AFTER optimizer.step().
    lr_max is the ALREADY-SCALED peak LR (e.g. ~4.8), not the base 0.3.
    """
    def __init__(self, optimizer, warmup_steps, total_steps, lr_max, lr_min=0.0):
        assert 0 <= warmup_steps < total_steps, "need 0 <= warmup < total"
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.lr_max = lr_max
        self.lr_min = lr_min
        self.step_count = 0
        # Set the LR for the very first optimizer step (step index 0).
        self._set_lr(self._lr_at(0))

    def _lr_at(self, step):
        if step < self.warmup_steps:
            # Linear warmup: reaches lr_max at step == warmup_steps.
            return self.lr_max * (step + 1) / self.warmup_steps
        progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        progress = min(1.0, progress)
        cosine = 0.5 * (1.0 + cos(pi * progress))
        return self.lr_min + (self.lr_max - self.lr_min) * cosine

    def _set_lr(self, lr):
        for group in self.optimizer.param_groups:
            if group.get("adam", False):
                group["lr"] = group["adam_lr"] * lr / self.lr_max
            elif group.get("lars_exclude", False):
                group["lr"] = lr * group.get("lr_scale", 1.0)
            else:
                group["lr"] = lr

    def step(self):
        self.step_count += 1
        self._set_lr(self._lr_at(self.step_count))

    def get_last_lr(self):
        return [g['lr'] for g in self.optimizer.param_groups]

    def state_dict(self):
        return {'step_count': self.step_count}

    def load_state_dict(self, sd):
        self.step_count = sd['step_count']
        self._set_lr(self._lr_at(self.step_count))
