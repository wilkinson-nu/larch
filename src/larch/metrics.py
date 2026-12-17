import torch
import torch.nn.functional as F
import torch.distributed as dist

@torch.no_grad()
def alignment(z_cat):
    z_cat = F.normalize(z_cat, dim=1)
    batch_size = z_cat.shape[0] // 2
    z_i, z_j = z_cat[:batch_size], z_cat[batch_size:]    
    cos = (z_i * z_j).sum(dim=1)
    return (2 - 2 * cos).mean()

@torch.no_grad()
def uniformity(z, t=2):
    z = F.normalize(z.float(), dim=1)
    sim = z @ z.T  # cosine similarity matrix since z is normalised
    sq_pdist = 2 - 2 * sim
    mask = ~torch.eye(z.size(0), device=z.device, dtype=torch.bool)
    vals = torch.exp(-t * sq_pdist)
    masked_sum = (vals * mask).sum()
    masked_cnt = mask.sum()
    return torch.log(masked_sum / masked_cnt)
    
@torch.no_grad()
def argmax_consistency(c_cat):
    batch_size = c_cat.shape[0] // 2
    c_i, c_j = c_cat[:batch_size], c_cat[batch_size:]
    
    argmax_i = torch.argmax(c_i, dim=1)
    argmax_j = torch.argmax(c_j, dim=1)
    
    same = (argmax_i == argmax_j).float()
    return same.mean()

@torch.no_grad()
def _top_eig(C, v=None, iters=30):
    """Largest eigenvalue of symmetric PSD C by power iteration (warm-startable)."""
    if v is None:
        v = torch.randn(C.shape[0], 1, dtype=C.dtype, device=C.device)
    for _ in range(iters):
        v = C @ v
        v = v / v.norm()
    return (v.T @ C @ v).squeeze(), v

@torch.no_grad()
def geometry_metrics(buffer, device, normalize=True, sim_stats=True):

    '''
    Each element in buffer is the concatenation of the two views from one training step (consecutive steps).

    Covariance-based metrics (lambdas, deff, rankme, l1 ratios) use the pooled within-group covariance: 
    each view of each batch is centered on its own mean, so step-to-step motion of the mean does not contaminate them.

    Motion of the batch mean across consecutive buffer entries is reported separately as mean_norm, mean_step and mean_cos.
    '''

    dim = buffer[0].shape[1]

    smat = torch.zeros(dim, dim, dtype=torch.float64, device=device)     # per view, per batch, centered
    smat_m = torch.zeros(dim, dim, dtype=torch.float64, device=device)   # view average, per batch, centered
    smat_d = torch.zeros(dim, dim, dtype=torch.float64, device=device)   # view difference, per batch, centered
    dof, dof_md = 0, 0
    batch_means = []
    top1_per_batch = [] # lambda_max of each batch's view-1 covariance (matches the loss)
    
    ## Keep track of values
    pos_buffer = []
    neg_buffer = []
    negmean_buffer = []

    ## For gathering
    world = dist.get_world_size()

    v_top = None
    ninf = float("-inf")
    
    def _centered_scatter(x):
        xc = x - x.mean(0)
        return xc.T @ xc

    ## loop over buffer
    for emb_cat_cpu in buffer:

        z_cat = emb_cat_cpu.to(device, non_blocking=True)        
        B = z_cat.shape[0]//2

        ## Optionally normalize
        if normalize: z_cat = z_cat / (z_cat.norm(dim=1, keepdim=True) + 1e-8)

        ## Gather from all GPUs
        gi = [torch.zeros_like(z_cat[:B]) for _ in range(world)]
        gj = [torch.zeros_like(z_cat[B:]) for _ in range(world)]
        dist.all_gather(gi, z_cat[:B].contiguous())
        dist.all_gather(gj, z_cat[B:].contiguous())
        z_i_all, z_j_all = torch.cat(gi), torch.cat(gj)
        N = z_i_all.shape[0]

        ## Within-group covariance: each view centered separately
        zi, zj = z_i_all.double(), z_j_all.double()
        si = _centered_scatter(zi)
        sj = _centered_scatter(zj)
        smat += si + sj
        dof += 2 * (N - 1)

        # Same value as eigvalsh(Xc Xc^T/(N-1))[-1], computed on the D×D form
        lam, v_top = _top_eig(si / (N - 1), v_top)
        top1_per_batch.append(lam)

        ## View average and difference, centered per batch
        m = 0.5 * (zi + zj)
        d = 0.5 * (zi - zj)
        smat_m += _centered_scatter(m)
        smat_d += _centered_scatter(d)
        dof_md += N - 1

        ## Batch mean (both views) for motion tracking
        batch_means.append(m.mean(0))
        
        #######################
        ### Geometry metrics ##
        #######################

        if sim_stats:
                        # Positives: row-wise dot products (identical for both directions)
            pos = (zi * zj).sum(1)
            pos_buffer.append(pos.float().repeat(2))

            # Mean negative, analytically: all pairs minus self minus positives
            z_all64 = torch.cat([zi, zj])
            s = z_all64.sum(0)
            total = s @ s
            self_sum = z_all64.pow(2).sum()
            n_neg = 2 * N * (2 * N - 2)
            negmean_buffer.append(((total - self_sum - 2 * pos.sum()) / n_neg).float())

            # Hard negatives: mask through diagonal views, no index tensors, no sync
            z_all = torch.cat([z_i_all, z_j_all])
            sim = z_all @ z_all.T
            sim.diagonal().fill_(ninf)
            sim[:N, N:].diagonal().fill_(ninf)
            sim[N:, :N].diagonal().fill_(ninf)
            neg_buffer.append(sim.amax(dim=1))
            del sim
        
    #######################
    # Effective dimension #
    #######################

    def _spectrum(s, n_dof):
        return torch.linalg.eigvalsh(s / n_dof).clamp_min(0)

    eigvals = _spectrum(smat, dof)
    deff = eigvals.sum() ** 2 / eigvals.pow(2).sum()
    l1_ratio = eigvals[-1] / eigvals.sum()

    ## RankMe
    s = eigvals.sqrt()
    p = s / s.sum() + 1e-7
    rankme = torch.exp(-(p * p.log()).sum())

    ## View-average and view-difference top-eigenvalue ratios
    ev_m = _spectrum(smat_m, dof_md)
    ev_d = _spectrum(smat_d, dof_md)
        
    ##########################
    # Motion of the mean     #
    ##########################

    nan = torch.tensor(float("nan"), dtype=torch.float64, device=device)
    mu = torch.stack(batch_means)                   # (n_batches, dim)
    mean_norm = mu.norm(dim=1).mean().item()
    mean_step, mean_cos = nan, nan
    if mu.shape[0] >= 2:
        steps = mu[1:] - mu[:-1]
        # Noise floor: each batch mean has E||noise||^2 ~ tr(C)/N_batch.
        floor_sq = 2.0 * ev_m.sum() / N
        step_sq = steps.pow(2).sum(dim=1).mean()
        mean_step = (step_sq - floor_sq).clamp_min(0).sqrt().item()
        if steps.shape[0] >= 2:
            mean_cos = F.cosine_similarity(steps[1:], steps[:-1], dim=1).mean().item()
    
    ## Return without sim_stats
    out = {
        "deff": deff.item(),
        "rankme": rankme.item(),
        "l1_ratio": l1_ratio.item(),
        "l1_ratio_mean": (ev_m[-1] / ev_m.sum()).item(),
        "l1_ratio_diff": (ev_d[-1] / ev_d.sum()).item(),
        "mean_norm": mean_norm,     # size of the batch mean
        "mean_step": mean_step,     # displacement of the mean between consecutive steps
        "mean_cos": mean_cos,       # ~-0.5 noise, ~0 jitter, ~+1 consistent drift
        "lambda0_perbatch": torch.stack(top1_per_batch).mean().item(),
        **{
            f"lambda{i}": val.item()
            for i, val in enumerate(eigvals.flip(0)[:10])
        },
    }

    if sim_stats:
        ## Calculate the SimCLR geometry values
        all_pos = torch.cat(pos_buffer, dim=0)
        all_neg = torch.cat(neg_buffer, dim=0)
        all_meanneg = torch.stack(negmean_buffer)
        gap = all_pos - all_neg

        out.update({
            "pos": all_pos.mean().item(),
            "hard_neg": all_neg.mean().item(),
            "mean_neg": all_meanneg.mean().item(),
            "gap": gap.mean().item(),
            "gap_std": gap.std(unbiased=False).item(),
        })
        
    return out

def simclr_geometry_metrics(buffer, device, normalize=True):
    return geometry_metrics(buffer, device, normalize, sim_stats=True)

def basic_geometry_metrics(buffer, device, normalize=True):
    return geometry_metrics(buffer, device, normalize, sim_stats=False)
