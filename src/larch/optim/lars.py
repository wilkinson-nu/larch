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

    def pop_interval_max(self):
        out, self.interval_max = self.interval_max, {}
        return out        
        
    @torch.no_grad()
    def step(self):
        
        # Clear statistics from the previous step
        collect_stats = getattr(self, "collect_stats", False)
        self.last_stats = {}

        for group_idx, group in enumerate(self.param_groups):
            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            trust_coef = group["trust_coef"]
            eps = group["eps"]
            lars_exclude = group.get("lars_exclude", False)
            names = group.get("names")
            use_adam = group.get("adam", False)
            
            ## Statistics for each parameter group
            group_stats = []

            for param_idx, p in enumerate(group["params"]):
                if p.grad is None:
                    continue

                ## Get the gradient norm before scaling
                grad_norm = torch.norm(p.grad)
                weight_norm = torch.norm(p)
                ## Only applied to LARS scaling to requested layers
                trust_ratio = torch.ones_like(weight_norm)
                
                state = self.state[p]
                if "init_sq" not in state:
                    state["init_sq"] = p.detach().double().pow(2).sum()

                if use_adam:
                    b1, b2 = group["adam_betas"]
                    if "exp_avg" not in state:
                        state["adam_t"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["adam_t"] += 1
                    t = state["adam_t"]
                    state["exp_avg"].mul_(b1).add_(p.grad, alpha=1 - b1)
                    state["exp_avg_sq"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                    denom = (state["exp_avg_sq"] / (1 - b2**t)).sqrt_().add_(eps)
                    buf = (state["exp_avg"] / (1 - b1**t)) / denom

                    ## This is just to use the same logging later
                    update = buf

                    ## Decoupled (AdamW) weights
                    if weight_decay != 0.0:
                        p.mul_(1 - lr * weight_decay)

                else: ## (LARS or SGD)

                    ## Weight decay, BEFORE getting the update norm
                    update = p.grad
                    if weight_decay != 0.0:
                        update = update.add(p, alpha=weight_decay)
                    update_norm = torch.norm(update)

                    ## Actually LARS
                    if not lars_exclude:
                    
                        # A trust ratio of one is the fallback for zero-norm
                        # weights or updates, allowing zero-initialized tensors
                        # to begin learning.
                        valid = (weight_norm > 0) & (update_norm > 0)
                        trust_ratio = torch.where(valid, trust_coef * weight_norm / (update_norm + eps), trust_ratio)
                        update = update.mul(trust_ratio)
                
                    if "momentum_buffer" not in state:
                        buf = state["momentum_buffer"] = update.detach().clone()
                    else:
                        buf = state["momentum_buffer"]
                        buf.mul_(momentum).add_(update)

                buf_norm = torch.norm(buf)

                # Keep track of the maximum values between logging steps
                step_norm = lr * buf_norm
                relative_step = torch.where(
                    weight_norm > 0, step_norm / weight_norm.clamp_min(1e-12),
                    torch.zeros_like(step_norm))
                current = torch.stack([relative_step, grad_norm])
                prev = self.interval_max.get(id(p))
                self.interval_max[id(p)] = current if prev is None else torch.maximum(prev, current)
                
                # Needs the pre-update weights. The applied update is -lr * buf,
                # so a positive value means the step increases ||p||.
                if collect_stats:
                    pre_sq = p.double().pow(2).sum()
                    radial_cos = -torch.dot(buf.flatten(), p.flatten()) / (
                        buf_norm * weight_norm).clamp_min(1e-12)
                
                # Apply update
                p.add_(buf, alpha=-lr)

                if collect_stats:
                    name = names[param_idx] if names is not None else f"group{group_idx}_param{param_idx}"
                    scaled_update_norm = torch.norm(update)
                    post_sq = p.double().pow(2).sum()
                    log_r = 0.5 * torch.log(post_sq / pre_sq.clamp_min(1e-300))
                    group_stats.append({
                        "pid": id(p),
                        "name": name,
                        "weight_norm": weight_norm.item(),
                        "grad_norm": grad_norm.item(),
                        "trust_ratio": trust_ratio.item(),
                        "relative_step": relative_step.item() if weight_norm > 0 else float("nan"),
                        "momentum_amplification": (buf_norm / scaled_update_norm.clamp_min(1e-12)).item(),
                        "decay_ratio": (weight_decay * weight_norm / grad_norm.clamp_min(1e-12)).item(),
                        "radial_cos": radial_cos.item(),
                        "fallback": bool(not lars_exclude and not valid),
                        "post_abs_max": p.abs().max().item(),
                        "sq": post_sq.item(),
                        "init_sq": state["init_sq"].double().item(),
                        "pre_sq": pre_sq.item(),
                        "log_r": log_r.item() if pre_sq > 0 else float("nan"),
                    })
                    
            self.last_stats[group_idx] = group_stats

            
class LARS_WSDScheduler:
    """Linear warmup -> constant lr_max -> optional decay to lr_min at the end.

    decay_start=None: constant LR after warmup, for as long as training runs.
    decay_start=S:    LR decays from step S to lr_min at total_steps.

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
            lr_max,
            lr_min=0.0,
            decay_start=None,
            shape="linear",
            total_steps=None
    ):
        if shape not in self.SHAPES:
            raise ValueError(f"unknown decay shape {shape!r}; expected one of {self.SHAPES}")
        if not 0 <= warmup_steps <= total_steps:
            raise ValueError(f"need 0 <= warmup_steps ({warmup_steps}) <= total_steps ({total_steps})")
        if decay_start is not None and not warmup_steps <= decay_start < total_steps:
            raise ValueError(f"need warmup_steps ({warmup_steps}) <= decay_start "
                             f"({decay_start}) < total_steps ({total_steps})")

        self.optimizer = optimizer
        self.lr_max = lr_max
        self.lr_min = lr_min
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.decay_start = decay_start
        self.shape = shape
        self.step_count = 0
        self._set_lr(self._lr_at(0))


    def _lr_at(self, step):

        ## Warmup
        if step < self.warmup_steps:
            return self.lr_max * (step + 1) / self.warmup_steps

        ## Stable
        if self.decay_start is None or step < self.decay_start:
            return self.lr_max

        ## Decay
        t = min(1.0, (step - self.decay_start)/ (self.total_steps - self.decay_start))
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
            "decay_start": self.decay_start,
        }

    def load_state_dict(self, sd):
        step = sd["step_count"]
        if sd["decay_start"] is not None and step > sd["decay_start"]:
            raise ValueError(f"Cannot resume a checkpoint mid-decay")
        if sd["warmup_steps"] != self.warmup_steps:
            raise ValueError(f"Inconsistent warmup steps with checkpoint ({sd['warmup_steps']})")
        if not isclose(sd["lr_max"], self.lr_max, rel_tol=1e-6):
            raise ValueError(f"Inconsistent lr_max with checkpoint ({sd['lr_max']:.6g})")
        if self.decay_start is not None and step != self.decay_start:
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
