import torch
import torch.nn as nn
import torch.nn.functional as F
from larch.distributed import GatherLayer
import torch.distributed as dist

class VICRegLossDistributed(nn.Module):
    def __init__(
        self,
        sim_coeff=25.0,
        std_coeff=25.0,
        cov_coeff=1.0,
        eps=1e-4,
    ):
        super().__init__()
        self.sim_coeff = sim_coeff
        self.std_coeff = std_coeff
        self.cov_coeff = cov_coeff
        self.eps = eps

    @staticmethod
    def off_diagonal(x):
        n, m = x.shape
        assert n == m
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

    def _std_hinge(self, x):
        std = torch.sqrt(x.var(dim=0, unbiased=False) + self.eps)
        return torch.mean(F.relu(1.0 - std))

    def _cov_penalty(self, x):
        n, d = x.shape
        xc = x - x.mean(dim=0)
        cov = xc.T @ xc / max(n - 1, 1)
        return self.off_diagonal(cov).pow(2).sum() / d
    
    def forward(self, emb_cat):
        assert emb_cat.shape[0] % 2 == 0

        batch_size = emb_cat.shape[0] // 2
        z1 = emb_cat[:batch_size]
        z2 = emb_cat[batch_size:]

        # Paired-view invariance. DDP averaging gives the global mean
        # when local batch sizes are equal.
        invariance_loss = F.mse_loss(z1, z2)

        # Variance and covariance should use the global distributed batch.
        z1_all = torch.cat(GatherLayer.apply(z1), dim=0)
        z2_all = torch.cat(GatherLayer.apply(z2), dim=0)

        variance_loss = self._std_hinge(z1_all) + self._std_hinge(z2_all)
        covariance_loss = self._cov_penalty(z1_all) + self._cov_penalty(z2_all)
        
        loss = (self.sim_coeff * invariance_loss
                + self.std_coeff * variance_loss 
                + self.cov_coeff * covariance_loss)

        return loss, {
            "invariance": invariance_loss.detach(),
            "variance": variance_loss.detach(),
            "covariance": covariance_loss.detach(),
        }
    

## This slightly speculative, an attempt to fix the shortcut on event number by adding a term which deliberately splits local batches by the number of hits
class VICRegLossModDistributed(nn.Module):
    def __init__(
        self,
        sim_coeff=25.0,
        std_coeff=25.0,
        cov_coeff=1.0,
        eps=1e-4,
        strat_lambda=0.0,       # 0 = standard VICReg; 1 = fully chunked variance
        cov_strat_lambda=0.0,
        strat_chunks=8,         # K: number of occupancy-quantile chunks per global batch
        eig_coeff=0.0,
        eig_iters=2
    ):
        super().__init__()
        self.sim_coeff = sim_coeff
        self.std_coeff = std_coeff
        self.cov_coeff = cov_coeff
        self.eps = eps
        self.strat_lambda = strat_lambda
        self.cov_strat_lambda = cov_strat_lambda
        self.strat_chunks = strat_chunks
        self.eig_coeff = eig_coeff
        self.eig_iters = eig_iters
        self.eig_cap = 5
        self.eig_ramp_start = 0
        self.eig_ramp_end = 1000
        
        # top-eigenvector estimates, one per view, lazily initialised
        self.v1 = None
        self.v2 = None

    def _eig_coeff_at(self, global_step):
        if global_step is None:
            return self.eig_coeff
        if global_step < self.eig_ramp_start:
            return 0.0
        if global_step >= self.eig_ramp_end:
            return self.eig_coeff
        frac = (global_step - self.eig_ramp_start) / (self.eig_ramp_end - self.eig_ramp_start)
        return self.eig_coeff * frac
        
    @staticmethod
    def off_diagonal(x):
        n, m = x.shape
        assert n == m
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

    def _std_hinge(self, x):
        std = torch.sqrt(x.var(dim=0, unbiased=False) + self.eps)
        return torch.mean(F.relu(1.0 - std))

    def _cov_penalty(self, x):
        n, d = x.shape
        xc = x - x.mean(dim=0)
        cov = xc.T @ xc / max(n - 1, 1)
        return self.off_diagonal(cov).pow(2).sum() / d

    def _corr_penalty(self, x):
        n, d = x.shape
        xc = x - x.mean(dim=0)
        xc = xc / torch.sqrt(xc.pow(2).sum(0) / max(n - 1, 1) + self.eps)  # unit-variance columns
        corr = xc.T @ xc / max(n - 1, 1)
        return self.off_diagonal(corr).pow(2).sum() / d

    def _init_v(self, d, device):
        g = torch.Generator(device=device).manual_seed(0)   # same on every rank
        v = torch.randn(d, device=device, generator=g)
        return v / v.norm()

    def _top_eig(self, x, v):
        """Returns r = d * lambda_max / trace (1 = isotropic), updated v, and ||v||_4^4."""
        n, d = x.shape
        xc = x - x.mean(dim=0)
        with torch.no_grad():
            xd = xc.detach()
            for _ in range(self.eig_iters):
                v = xd.T @ (xd @ v)
                v = v / v.norm().clamp_min(1e-12)
            tr = xd.pow(2).sum() / max(n - 1, 1)          # detached: don't reward inflating all variances
        lam = (xc @ v).pow(2).sum() / max(n - 1, 1)       # differentiable Rayleigh quotient
        return d * lam / tr, v, lam, v.pow(4).sum()

    def _spectral_hinge(self, x):
        n = x.shape[0]
        xc = x - x.mean(dim=0)
        cov = xc.T @ xc / max(n - 1, 1)
        ev = torch.linalg.eigvalsh(cov.double()).float()
        return F.relu(ev - self.eig_cap).pow(2).sum(), ev.detach()
    
    def _gather_no_grad(self, x):
        if not (dist.is_available() and dist.is_initialized()): return x
        out = [torch.empty_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(out, x.contiguous())
        return torch.cat(out, dim=0)

    def _chunk_idx(self, key_all):
        order = torch.argsort(key_all, stable=True)
        return torch.tensor_split(order, self.strat_chunks)

    def _chunked_var(self, z1_all, z2_all, key_all):
        var_per_chunk, key_std = [], []
        for idx in self._chunk_idx(key_all):
            var_per_chunk.append(self._std_hinge(z1_all[idx]) + self._std_hinge(z2_all[idx]))
            key_std.append(key_all[idx].std(unbiased=False))
        var_per_chunk = torch.stack(var_per_chunk)
        return var_per_chunk.mean(), var_per_chunk, torch.stack(key_std)

    def _chunked_cov(self, z1_all, z2_all, key_all):
        cov_per_chunk = torch.stack([
            self._cov_penalty(z1_all[idx]) + self._cov_penalty(z2_all[idx])
            for idx in self._chunk_idx(key_all)
        ])
        return cov_per_chunk.mean(), cov_per_chunk

    def _chunked_corr(self, z1_all, z2_all, key_all):
        corr_per_chunk = torch.stack([
            self._corr_penalty(z1_all[idx]) + self._corr_penalty(z2_all[idx])
            for idx in self._chunk_idx(key_all)
        ])
        return corr_per_chunk.mean(), corr_per_chunk
    

    ## This now requires a key to be given for stratifying the number of events into sub-batches
    def forward(self, emb_cat, strat_key, cov_key=None, global_step=None):
        assert emb_cat.shape[0] % 2 == 0

        batch_size = emb_cat.shape[0] // 2
        z1 = emb_cat[:batch_size]
        z2 = emb_cat[batch_size:]

        # Paired-view invariance. DDP averaging gives the global mean
        # when local batch sizes are equal.
        invariance_loss = F.mse_loss(z1, z2)

        # Variance and covariance should use the global distributed batch.
        z1_all = torch.cat(GatherLayer.apply(z1), dim=0)
        z2_all = torch.cat(GatherLayer.apply(z2), dim=0)

        var_global = self._std_hinge(z1_all) + self._std_hinge(z2_all)
        cov_global = self._cov_penalty(z1_all) + self._cov_penalty(z2_all)
        corr_global = self._corr_penalty(z1_all) + self._corr_penalty(z2_all)        

        ## Top eigenvalue calculation
        d = z1_all.shape[1]
        if self.v1 is None:
            self.v1 = self._init_v(d, z1_all.device)
            self.v2 = self.v1.clone()
        v1_prev = self.v1

        eig_coeff = self._eig_coeff_at(global_step)
        with torch.set_grad_enabled(self.eig_coeff > 0.0):
            r1, self.v1, lam1, v4_1 = self._top_eig(z1_all, self.v1)
            r2, self.v2, lam2, v4_2 = self._top_eig(z2_all, self.v2)
        ## eig_loss = (r1 - 1).pow(2) + (r2 - 1).pow(2)

        with torch.set_grad_enabled(self.eig_coeff > 0.0):
            s1, ev1 = self._spectral_hinge(z1_all)
            s2, ev2 = self._spectral_hinge(z2_all)
        eig_loss = s1 + s2
        
        ## Now deal with the stratified sub-batches
        lam = self.strat_lambda
        assert strat_key.shape[0] == batch_size
        key_all = self._gather_no_grad(strat_key.detach().float().to(emb_cat.device))
        cov_key_all = key_all if cov_key is None else \
            self._gather_no_grad(cov_key.detach().float().to(emb_cat.device))
        
        ## Calculate the chunked variance
        with torch.set_grad_enabled(lam > 0.0):
            var_chunk, var_per_chunk, key_std = self._chunked_var(z1_all, z2_all, key_all)

        ## Add to the variance loss
        variance_loss = (1.0 - lam) * var_global + lam * var_chunk if lam > 0.0 else var_global

        clam = self.cov_strat_lambda
        with torch.set_grad_enabled(clam > 0.0):
            corr_chunk, corr_per_chunk = self._chunked_corr(z1_all, z2_all, cov_key_all)
        covariance_loss = (1.0 - clam) * corr_global + clam * corr_chunk if clam > 0.0 else corr_global
        
        loss = (
            self.sim_coeff * invariance_loss
            + self.std_coeff * variance_loss
            + self.cov_coeff * covariance_loss
            + eig_coeff * eig_loss
        )

        ## Check whether an additional term would be useful
        z1_std = torch.sqrt(z1_all.var(dim=0, unbiased=False) + self.eps)
        z1_excess = F.relu(z1_std - 2.0).pow(2).sum()
        z2_std = torch.sqrt(z2_all.var(dim=0, unbiased=False) + self.eps)
        z2_excess = F.relu(z2_std - 2.0).pow(2).sum()        
        excess = z1_excess + z2_excess
        
        logs = {
            "invariance": invariance_loss.detach(),
            "variance_global": var_global.detach(),
            "variance": variance_loss.detach(),
            "variance_chunked": var_chunk.detach(),
            "variance_gap": (var_chunk - var_global).detach(),
            "variance_excess": excess.detach(),
            "covariance_global": cov_global.detach(),
            "correlation_global": corr_global.detach(),            
            "covariance": covariance_loss.detach(),
            "covariance_chunked": corr_chunk.detach(),
            "covariance_gap": (corr_chunk - corr_global).detach(),
            "eig_top1": ev1[-1], "eig_top2": ev1[-2], "eig_top5": ev1[-5],
            "eig_n_above_cap": (ev1 > self.eig_cap).sum().float(),
            "eig_r": 0.5 * (r1 + r2).detach(),                     # 1 = isotropic
            "eig_loss": eig_loss.detach(),
            #"eig_v_cos": torch.dot(self.v1, v1_prev).abs(),        # direction stability between steps
            #"eig_v_l4": 0.5 * (v4_1 + v4_2),                       # ~1/d spread, ~1 axis-aligned
            #"eig_cov_share": ((lam1**2 * (1 - v4_1)) / d).detach() # top direction's contribution to view-1 cov term
            #/ self._cov_penalty(z1_all).detach().clamp_min(1e-12),
        }

        ## Track what is happening for each chunk
        width = len(str(self.strat_chunks - 1))
        for i in range(self.strat_chunks):
            logs[f"variance_chunk_{i:0{width}d}"] = var_per_chunk[i].detach()
            
        terms = {"inv": self.sim_coeff * invariance_loss,
                 "var": self.std_coeff * variance_loss,
                 "cov": self.cov_coeff * covariance_loss}
        if self.eig_coeff > 0: terms["eig"]= eig_coeff * eig_loss
            
        for k, t in terms.items():
            g, = torch.autograd.grad(t, emb_cat, retain_graph=True, allow_unused=True)
            sq = torch.zeros((), device=emb_cat.device) if g is None else g.detach().float().pow(2).sum()
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(sq)            # global norm across ranks
            logs[f"gnorm_{k}"] = sq.sqrt()
            
        return loss, logs
