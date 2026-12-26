"""EpiCover: epitope prediction as differentiable set prediction.

EpiCoverBase enumerates a sphere of fixed radius around every surface residue, keeps
the k = 7 best by a region score, and lets no residue outside those spheres be
called an epitope. Its authors name both limits themselves: a fixed radius does
not adapt to antigens of different size and shape, and a hard region constraint
cannot recover when every top-k region misses the real site.

This replaces the whole enumerate-then-select pipeline with a query decoder. M
learnable queries cross-attend to the residue embeddings; each emits a centre,
its OWN width, a soft membership mask over residues, and a confidence. The
predicted set is matched to the antigen's true epitope patches -- connected
components of the epitope residues, not the flat union -- by Hungarian
assignment, so the model is trained on the object it is asked to produce.

Three consequences follow from the construction rather than from a penalty:
the radius is per-query and learned; confidence is continuous, so a wrong
first-ranked patch is recoverable; and a mask is a smooth function of distance
to a centre, so spatial coherence is built in.

What this file deliberately keeps from the existing pipeline: the cached ESM-C
embeddings and the existing whole-antigen graphs. Changing the encoder at the
same time as the decoder would make any difference unattributable, and ESM-C is
the stronger encoder by the original paper's own ablation.

A note the measurements force. Removing the EGNN entirely was just measured to
IMPROVE AP on 5/5 splits (+0.0086), and masking its 256 output dimensions to
zero costs nothing on the trained model. So `n_layers` defaults to 2, not the
4-6 a deeper backbone would suggest, and 0 is a supported setting: on this
dataset the backbone has to earn its place rather than be assumed.
"""
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class QueryDecoder(nn.Module):
    """M queries attending over residues, each emitting one soft region.

    The membership logit of residue i under query m is

        s_mi = (q_m . W h_i) / sqrt(d)  -  ||x_i - c_m||^2 / (2 sigma_m^2)

    a content term and a geometric term. The geometric term is what makes the
    mask a region rather than an arbitrary subset, and sigma_m is produced from
    the query itself, so width adapts per antigen and per site instead of being
    the one constant 18 A the original pipeline uses everywhere.
    """

    def __init__(self, d_model: int, n_queries: int = 10, n_layers: int = 3,
                 n_heads: int = 4, dropout: float = 0.1,
                 sigma_init: float = 12.0, sigma_min: float = 4.0,
                 sigma_max: float = 30.0):
        super().__init__()
        self.n_queries = n_queries
        self.d_model = d_model
        self.sigma_min, self.sigma_max = sigma_min, sigma_max

        self.query = nn.Parameter(torch.randn(n_queries, d_model) * 0.02)
        self.layers = nn.ModuleList([
            nn.ModuleDict(dict(
                norm_q=nn.LayerNorm(d_model),
                attn=nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                           batch_first=True),
                norm_f=nn.LayerNorm(d_model),
                ffn=nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(),
                                  nn.Dropout(dropout),
                                  nn.Linear(2 * d_model, d_model)),
            )) for _ in range(n_layers)
        ])
        self.to_centre = nn.Linear(d_model, d_model)   # scores the centre attention
        self.to_member = nn.Linear(d_model, d_model)   # content term of the mask
        self.to_conf = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        # sigma is produced in log space and squashed, so it cannot collapse to
        # zero (one residue) or blow up to cover the whole antigen
        s0 = (sigma_init - sigma_min) / (sigma_max - sigma_min)
        self.to_logsigma = nn.Linear(d_model, 1)
        nn.init.zeros_(self.to_logsigma.weight)
        self.to_logsigma.bias.data.fill_(torch.logit(torch.tensor(s0)).item())

    def forward(self, h: torch.Tensor, x: torch.Tensor,
                surface: torch.Tensor) -> Dict[str, torch.Tensor]:
        """h [N, d] residue features, x [N, 3] CA coords, surface [N] bool.

        Returns per-query masks [M, N], confidences [M], centres [M, 3] and
        widths [M]. Everything is for ONE antigen; batching is handled by the
        caller, because the Hungarian matching is per antigen anyway.
        """
        q = self.query
        kv = h.unsqueeze(0)
        for layer in self.layers:
            qn = layer['norm_q'](q).unsqueeze(0)
            a, _ = layer['attn'](qn, kv, kv, need_weights=False)
            q = q + a.squeeze(0)
            q = q + layer['ffn'](layer['norm_f'](q))

        # centre: an attention distribution over SURFACE residues only, so a
        # query cannot place its centre in the protein core
        cen_logit = self.to_centre(q) @ h.t() / self.d_model ** 0.5   # [M, N]
        cen_logit = cen_logit.masked_fill(~surface.unsqueeze(0), float('-inf'))
        cen_w = torch.softmax(cen_logit, dim=-1)
        centre = cen_w @ x                                            # [M, 3]

        sigma = self.sigma_min + (self.sigma_max - self.sigma_min) * \
            torch.sigmoid(self.to_logsigma(q)).squeeze(-1)            # [M]

        content = self.to_member(q) @ h.t() / self.d_model ** 0.5     # [M, N]
        d2 = torch.cdist(centre, x).pow(2)                            # [M, N]
        mask_logit = content - d2 / (2 * sigma.unsqueeze(-1) ** 2)

        return dict(mask_logit=mask_logit, conf_logit=self.to_conf(q).squeeze(-1),
                    centre=centre, sigma=sigma, centre_weight=cen_w)


def readout(mask_logit: torch.Tensor, conf_logit: torch.Tensor,
            temperature: float = 1.0) -> torch.Tensor:
    """Per-residue logit from the set, as a confidence-weighted soft OR.

    logsumexp over queries rather than a max, so gradient reaches every query
    that covers the residue, and weighted by confidence so a query the model
    does not believe cannot assert a residue on its own.
    """
    w = F.logsigmoid(conf_logit).unsqueeze(-1)        # <= 0, a log-probability
    return temperature * torch.logsumexp((mask_logit + w) / temperature, dim=0)


def soft_dice_loss(pred_logit: torch.Tensor, target: torch.Tensor,
                   eps: float = 1.0) -> torch.Tensor:
    p = torch.sigmoid(pred_logit)
    num = 2 * (p * target).sum(-1) + eps
    den = p.sum(-1) + target.sum(-1) + eps
    return 1 - num / den


@torch.no_grad()
def hungarian_match(mask_logit: torch.Tensor, conf_logit: torch.Tensor,
                    targets: torch.Tensor, w_dice: float = 2.0,
                    w_bce: float = 1.0, w_conf: float = 1.0):
    """Assign queries to true patches by total cost. Returns (rows, cols).

    Costs combine the two terms the mask loss uses plus the confidence, so the
    assignment optimises the quantity actually trained rather than a proxy.
    """
    from scipy.optimize import linear_sum_assignment
    import numpy as np
    M, N = mask_logit.shape
    K = targets.shape[0]
    if K == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    ml = mask_logit.unsqueeze(1).expand(M, K, N)
    tg = targets.unsqueeze(0).expand(M, K, N).float()
    dice = soft_dice_loss(ml.reshape(-1, N), tg.reshape(-1, N)).view(M, K)
    bce = F.binary_cross_entropy_with_logits(ml, tg, reduction='none').mean(-1)
    conf = -F.logsigmoid(conf_logit).unsqueeze(1).expand(M, K)
    cost = (w_dice * dice + w_bce * bce + w_conf * conf).cpu().numpy()
    return linear_sum_assignment(cost)


def set_loss(out: Dict[str, torch.Tensor], targets: torch.Tensor,
             union: torch.Tensor, valid: Optional[torch.Tensor] = None,
             w_dice: float = 2.0, w_bce: float = 1.0, w_conf: float = 1.0,
             w_read: float = 1.0, focal_gamma: float = 2.0,
             pos_weight: float = 8.0) -> Dict[str, torch.Tensor]:
    """Hungarian set loss plus the per-residue readout.

    `valid` marks the residues that count. Buried residues are ignored rather
    than scored as negatives: the labels are defined as epitope AND surface, so
    a buried residue is a negative by construction and including it inflates
    every metric -- measured at 51.7% of residues on this dataset, carrying 0
    epitopes and nearly half the apparent margin over a per-residue baseline.
    """
    ml, cl = out['mask_logit'], out['conf_logit']
    M, N = ml.shape
    dev = ml.device
    if valid is None:
        valid = torch.ones(N, dtype=torch.bool, device=dev)

    rows, cols = hungarian_match(ml[:, valid], cl, targets[:, valid],
                                 w_dice, w_bce, w_conf)
    tgt_conf = torch.zeros(M, device=dev)
    loss_mask = torch.zeros((), device=dev)
    if len(rows):
        r = torch.as_tensor(rows, device=dev, dtype=torch.long)
        c = torch.as_tensor(cols, device=dev, dtype=torch.long)
        tgt_conf[r] = 1.0
        mp, tt = ml[r][:, valid], targets[c][:, valid].float()
        loss_mask = (w_dice * soft_dice_loss(mp, tt).mean()
                     + w_bce * F.binary_cross_entropy_with_logits(mp, tt))

    # with no queries at all (the dense control) this is a mean over an
    # empty tensor, which is NaN and poisons the total
    loss_conf = (F.binary_cross_entropy_with_logits(cl, tgt_conf)
                 if cl.numel() else torch.zeros((), device=dev))

    # readout, focal on the union mask. The model's own residue_logit is used
    # when it exposes one: the dense control has no masks at all, so
    # recomputing the readout from them would detach the only head it has.
    z_full = out.get('residue_logit')
    if z_full is None:
        z_full = readout(ml, cl)
    z = z_full[valid]
    y = union[valid].float()
    p = torch.sigmoid(z)
    w = torch.where(y > 0, torch.full_like(y, pos_weight), torch.ones_like(y))
    focal = (w * (1 - torch.where(y > 0, p, 1 - p)) ** focal_gamma
             * F.binary_cross_entropy_with_logits(z, y, reduction='none')).mean()

    total = loss_mask + w_conf * loss_conf + w_read * focal
    return dict(loss=total, loss_mask=loss_mask.detach(),
                loss_conf=loss_conf.detach(), loss_read=focal.detach(),
                n_matched=torch.tensor(float(len(rows))))


def patches_from_labels(labels: torch.Tensor, coords: torch.Tensor,
                        link: float = 6.0, min_size: int = 2) -> torch.Tensor:
    """Epitope residues split into connected components -> [K, N] masks.

    The dataset's label is a union over every antibody solved against the
    antigen, and on this data the per-antibody epitopes are nearly disjoint
    (median inter-antibody IoU 0.0). Single linkage on the surface recovers the
    separate patches without needing per-antibody attribution, which is not
    available for about 30% of the positives.
    """
    import numpy as np
    lab = labels.detach().cpu().numpy() > 0
    idx = np.flatnonzero(lab)
    N = len(lab)
    if len(idx) == 0:
        return torch.zeros((0, N), dtype=torch.bool, device=labels.device)
    xyz = coords.detach().cpu().numpy()[idx]
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    adj = d <= link
    seen, comps = set(), []
    for a in range(len(idx)):
        if a in seen:
            continue
        stack, comp = [a], []
        seen.add(a)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in np.flatnonzero(adj[u]):
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        if len(comp) >= min_size:
            comps.append(idx[comp])
    out = torch.zeros((len(comps), N), dtype=torch.bool, device=labels.device)
    for j, c in enumerate(comps):
        out[j, torch.as_tensor(c, device=labels.device)] = True
    return out
