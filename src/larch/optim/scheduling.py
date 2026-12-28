import torch
import math
from torch import optim
from larch.optim.lars import LARS, LARS_CosineScheduler, LARS_WSDScheduler
from larch.distributed import print0, unwrap

def build_onecycle(optimizer, max_lr, total_steps):
    return optim.lr_scheduler.OneCycleLR(optimizer,
                                         max_lr=max_lr,
                                         total_steps=total_steps,
                                         pct_start=0.1,
                                         div_factor=25,
                                         final_div_factor=1e4,
                                         cycle_momentum=False)

def get_opt_and_sched(args, encoder, heads, total_steps, world_size, print_debug=False):

    lr_scheduler = None
    wd_scheduler = None
    optimizer    = None

    omit_adam_lr=getattr(args, "omit_adam_lr", None)
    if omit_adam_lr is not None and omit_adam_lr < 0:
        omit_adam_lr = None

    ## Sort out the parameter groups
    param_groups = build_param_groups(encoder,
                                      heads,
                                      args.weight_decay,
                                      bool(args.weight_decay_head),
                                      args.non_lars_lr_scale,
                                      args.non_lars_weight_decay,
                                      res_gamma_wd=args.weight_decay_res_gamma,
                                      omit_adam_lr=omit_adam_lr,
                                      print_debug=print_debug)
    
    ## Sort out the optimizer (one for each GPU...)
    if args.optimizer == 'lars':
        if print_debug:
            print0(f"Optimizer = LARS; LR = {args.lr} ({args.lr*(args.batch_size*world_size/256)}); trust = {args.lars_trust_coeff}; mom = {args.lars_momentum}")
        corr_lr = args.lr * (args.batch_size*world_size / 256)
        optimizer = LARS(
            param_groups,
            lr=corr_lr,
            momentum=args.lars_momentum,
            trust_coef=args.lars_trust_coeff,
        )

        warmup_steps = min(1000, int(0.05 * total_steps))

    if args.scheduler == "cosine":
        scheduler = LARS_CosineScheduler(optimizer,
                                         warmup_steps,
                                         total_steps,
                                         lr_max=corr_lr,
                                         lr_min=corr_lr*args.final_lr_frac)
    elif args.scheduler == "wsd":
        steps_per_epoch = total_steps // args.nepoch

        ## Deal with some edge case
        if args.decay_start_epoch is None:
            decay_start_step = None
        else:
            if args.decay_start_epoch == args.nepoch:
                decay_start_step = total_steps
            else:
                decay_start_step = args.decay_start_epoch * steps_per_epoch
        
        warmup_steps = min(args.warmup_epochs*steps_per_epoch, total_steps)
        scheduler = LARS_WSDScheduler(optimizer,
                                      lr_max=corr_lr,
                                      warmup_steps=warmup_steps,
                                      total_steps=total_steps,
                                      decay_start_step=decay_start_step,
                                      lr_min=corr_lr * args.final_lr_frac,
                                      shape=args.decay_shape)

    ## Default to adam
    else:
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=args.lr,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
        if args.scheduler == "step":
            scheduler = optim.lr_scheduler.MultiStepLR(optimizer,
                                                       milestones=[150,300,450],
                                                       gamma=0.1,
                                                       last_epoch=-1,
                                                       verbose=False)
        else:
            ## Default to "onecycle"
            scheduler = build_onecycle(optimizer, args.lr, total_steps)
    
    return optimizer, scheduler


def build_param_groups(encoder,
                       heads,
                       weight_decay,
                       weight_decay_head=False,
                       non_lars_lr_scale=1.0,   # SGD branch only
                       non_lars_weight_decay=0.0,
                       res_gamma_wd=0.0,
                       omit_adam_lr=None,
                       omit_betas=(0.9, 0.95),
                       print_debug=False):
    """
    Four groups, for both the Adam and SGD non-LARS branches:
      enc       : encoder weights          -> LARS, weight_decay
      omit      : 1-D params and biases    -> Adam/SGD, non_lars_weight_decay
      head      : head weights             -> LARS, weight_decay if weight_decay_head
      res_gamma : encoder residual gammas  -> Adam/SGD, res_gamma_wd
                  (0 = identity block, so decaying toward 0 is a sensible prior and
                  stops gamma absorbing scale removed from the decayed LARS weights)

    WD meaning differs by branch. Adam is decoupled: shrink per step = adam_lr * wd.
    SGD is coupled into the gradient: shrink per step ~ lr * lr_scale * wd / (1 - momentum).
    The same res_gamma_wd value is therefore not comparable across branches.
    """
    res_gamma_ids = set()
    if encoder is not None:
        res_gamma_ids = {id(p) for p in unwrap(encoder).residual_gammas() if p is not None}

    buckets = {k: ([], []) for k in ("enc", "omit", "head", "res_gamma")}

    def add(module, weight_bucket, prefix=""):
        for name, p in module.named_parameters():
            if not p.requires_grad:
                continue
            if id(p) in res_gamma_ids:
                key = "res_gamma"
            elif p.ndim == 1 or name.endswith(".bias"):
                key = "omit"
            else:
                key = weight_bucket
            buckets[key][0].append(p)
            buckets[key][1].append(prefix + name)

    if encoder is not None:
        add(encoder, "enc")
    for head_name, module in heads.items():
        add(module, "head", prefix=f"{head_name}.")

    n_found = len(buckets["res_gamma"][0])
    if n_found != len(res_gamma_ids):
        raise RuntimeError(f"Found {n_found} of {len(res_gamma_ids)} residual gammas "
                           "among trainable encoder parameters")

    non_lars = dict(lars_exclude=True,
                    adam=omit_adam_lr is not None,
                    adam_lr=omit_adam_lr,
                    adam_betas=omit_betas,
                    lr_scale=non_lars_lr_scale)

    spec = [  # (name, weight decay, extra settings). res_gamma last: keeps existing group indices
        ("enc",       weight_decay,                                   dict(lars_exclude=False)),
        ("omit",      non_lars_weight_decay,                          non_lars),
        ("head",      weight_decay if weight_decay_head else 0.0,     dict(lars_exclude=False)),
        ("res_gamma", res_gamma_wd,                                   non_lars),
    ]
    groups = [dict(group_name=name, params=buckets[name][0], names=buckets[name][1],
                   weight_decay=wd, **extra)
              for name, wd, extra in spec]

    if print_debug:
        print0("Parameter groups:")
        for g in groups:
            opt = "LARS" if not g["lars_exclude"] else ("AdamW" if g.get("adam") else "SGD")
            print0(f"{g['group_name'].upper()} ({len(g['params'])} tensors): "
                   f"{opt}, wd={g['weight_decay']:g}")
            for name, p in zip(g["names"], g["params"]):
                print0(f"  {name:60s} {tuple(p.shape)}")

    return groups
