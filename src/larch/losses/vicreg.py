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
        inv_loss = F.mse_loss(z1, z2)

        # Variance and covariance should use the global distributed batch.
        z1_all = torch.cat(GatherLayer.apply(z1), dim=0)
        z2_all = torch.cat(GatherLayer.apply(z2), dim=0)

        var_loss = self._std_hinge(z1_all) + self._std_hinge(z2_all)
        cov_loss = self._cov_penalty(z1_all) + self._cov_penalty(z2_all)
        
        loss = (self.sim_coeff * inv_loss
                + self.std_coeff * var_loss 
                + self.cov_coeff * cov_loss)

        return loss, {
            "inv": inv_loss.detach(),
            "var": var_loss.detach(),
            "cov": cov_loss.detach(),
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
        strat_chunks=8,         # K: number of occupancy-quantile chunks per global batch
        use_cov=False,          # True = covariance (standard VICReg); False = use correlation
    ):
        super().__init__()
        self.sim_coeff = sim_coeff
        self.std_coeff = std_coeff
        self.cov_coeff = cov_coeff
        self.eps = eps
        self.strat_lambda = strat_lambda
        self.strat_chunks = strat_chunks
        self.use_cov = use_cov

        ## This defines the return value for the loss parts
        self.part_names = ("inv", "var", "decorr")
        
    @staticmethod
    def off_diagonal(x):
        n, m = x.shape
        assert n == m
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

    def _std_hinge(self, x):
        std = torch.sqrt(x.var(dim=0, unbiased=False) + self.eps)
        return torch.mean(F.relu(1.0 - std))

    def _decorrelation_penalties(self, x, grad_enabled):
        n, d = x.shape
        denom = max(n - 1, 1)
        xc = x - x.mean(dim=0)

        with torch.set_grad_enabled(grad_enabled and self.use_cov):
            cov = xc.T @ xc / denom
            cov_pen = self.off_diagonal(cov).pow(2).sum() / d

        with torch.set_grad_enabled(grad_enabled and not self.use_cov):
            xn = xc / torch.sqrt(xc.pow(2).sum(0) / denom + self.eps)  # unit-variance columns
            corr = xn.T @ xn / denom
            corr_pen = self.off_diagonal(corr).pow(2).sum() / d

        return cov_pen, corr_pen

    @staticmethod
    def _gather_no_grad(x):
        if not (dist.is_available() and dist.is_initialized()): return x
        out = [torch.empty_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(out, x.contiguous())
        return torch.cat(out, dim=0)

    def _chunked_var(self, z1_all, z2_all, key_all):
        order = torch.argsort(key_all, stable=True)
        per_chunk = torch.stack([
            self._std_hinge(z1_all[idx]) + self._std_hinge(z2_all[idx])
            for idx in torch.tensor_split(order, self.strat_chunks)
        ])
        return per_chunk.mean()

    ## This now requires a key to be given for stratifying the number of events into sub-batches
    def forward(self, emb_cat, strat_key, diagnostics=False):
        assert emb_cat.shape[0] % 2 == 0
        grad_enabled = torch.is_grad_enabled()
        
        batch_size = emb_cat.shape[0] // 2
        z1 = emb_cat[:batch_size]
        z2 = emb_cat[batch_size:]

        # Paired-view invariance. DDP averaging gives the global mean when local batch sizes are equal
        inv_loss = F.mse_loss(z1, z2)

        # Variance and covariance should use the global distributed batch.
        z1_all = torch.cat(GatherLayer.apply(z1), dim=0)
        z2_all = torch.cat(GatherLayer.apply(z2), dim=0)

        var_global = self._std_hinge(z1_all) + self._std_hinge(z2_all)
        
        ## Sort out the covariance/correlation
        cov1, corr1 = self._decorrelation_penalties(z1_all, grad_enabled)
        cov2, corr2 = self._decorrelation_penalties(z2_all, grad_enabled)
        cov_loss, corr_loss = cov1 + cov2, corr1 + corr2
        decorr_loss = cov_loss if self.use_cov else corr_loss
        
        ## Now deal with the stratified sub-batches
        lam = self.strat_lambda
        assert strat_key.shape[0] == batch_size
        key_all = self._gather_no_grad(strat_key.detach().float().to(emb_cat.device))
        
        ## Calculate the chunked variance
        with torch.set_grad_enabled(lam > 0.0):
            var_chunk = self._chunked_var(z1_all, z2_all, key_all)

        ## Add to the variance loss
        var_loss = (1.0 - lam) * var_global + lam * var_chunk if lam > 0.0 else var_global

        terms = {
            "inv": self.sim_coeff * inv_loss,
            "var": self.std_coeff * var_loss,
            "decorr": self.cov_coeff * decorr_loss,
        }
        loss = terms["inv"] + terms["var"] + terms["decorr"]

        # Fixed schema: one entry per part_names, every step, every rank
        parts = torch.stack([terms[k] for k in self.part_names]).detach()
        
        # Free-form: consumed only on logging steps
        logs = {
            "var_global": var_global.detach(),
            "var_chunk": var_chunk.detach(),
            "var_gap": (var_chunk - var_global).detach(),
            "cov_loss": cov_loss.detach(),
            "corr_loss": corr_loss.detach(),
        }

        ## Gate the gradient diagnostics as they're expensive
        if diagnostics and grad_enabled:
            sqs = []
            for t in terms.values():
                g, = torch.autograd.grad(t, emb_cat, retain_graph=True, allow_unused=True)
                sqs.append(torch.zeros((), device=emb_cat.device) if g is None
                           else g.detach().float().pow(2).sum())
            sq = torch.stack(sqs)
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(sq)
            for k, v in zip(terms, sq.sqrt()):
                logs[f"gnorm_{k}"] = v
                
        return loss, parts, logs
