"""The full EpiCover network: encoder, optional backbone, query decoder.

The encoder front end is deliberately the same one EpiCoverBase uses -- cached ESM-C
projected to 512, plus dihedral features, plus RSA -- so that any difference
against EpiCoverBase is attributable to the decoder and the set objective, not to a
new feature stack. Changing both at once would make the comparison unreadable.

`n_gnn` defaults to 2 and 0 is supported. That is not timidity: removing the
EGNN from EpiCoverBase entirely was measured to raise AP on 5/5 splits (+0.0086), and
zeroing its 256 output dimensions on the trained weights costs nothing
(0.2929 -> 0.2936). On this dataset a deeper geometric backbone is a hypothesis
to test, not a default to assume.
"""
from typing import Dict, Optional

import torch
import torch.nn as nn

from .activation import get_activation
from .dihedral import DihedralFeatures
from .EGNN import EGNNLayer
from .epicover import QueryDecoder, readout


class EpiCoverNet(nn.Module):
    def __init__(self, in_dim: int = 2560, d_model: int = 512,
                 n_gnn: int = 2, edge_dim: int = 32, n_queries: int = 10,
                 n_dec_layers: int = 3, n_heads: int = 4, dropout: float = 0.1,
                 rsa: bool = True, dihedral: bool = True,
                 sigma_init: float = 12.0, sigma_min: float = 4.0,
                 sigma_max: float = 30.0, surface_rsa: float = 0.25,
                 activation: str = 'gelu'):
        super().__init__()
        self.rsa, self.dihedral, self.surface_rsa = rsa, dihedral, surface_rsa
        self.n_gnn = n_gnn

        self.proj = nn.Sequential(nn.Linear(in_dim, d_model),
                                  get_activation(activation), nn.Dropout(dropout))
        if dihedral:
            self.dihedral_features = DihedralFeatures(d_model)
        d_in = d_model + (1 if rsa else 0)

        self.gnn = nn.ModuleList()
        d_cur = d_in
        for _ in range(n_gnn):
            # coord_norm=False on purpose: InstanceNorm on the coordinates was
            # measured to break rotation invariance (1.1% deviation, restored to
            # 8e-07 when off) while costing nothing in accuracy, so the new model
            # does not inherit the defect.
            self.gnn.append(EGNNLayer(d_cur, d_model, d_model,
                                      edges_in_d=edge_dim,
                                      act_fn=get_activation(activation),
                                      dropout=dropout, dist_clamp=400.0,
                                      coord_norm=False))
            d_cur = d_model
        # the encoder output the decoder reads: the pre-GNN features are kept
        # alongside the GNN output, matching EpiCoverBase's concat, so that n_gnn = 0
        # and n_gnn = 2 differ only by what the GNN adds
        self.d_enc = d_in + (d_model if n_gnn else 0)
        self.enc_norm = nn.LayerNorm(self.d_enc)
        # The encoder width is 513 or 1025 -- RSA adds one dimension and no head
        # count divides either -- so the decoder runs at its own round width.
        self.to_dec = nn.Linear(self.d_enc, d_model)
        self.decoder = QueryDecoder(d_model, n_queries=n_queries,
                                    n_layers=n_dec_layers, n_heads=n_heads,
                                    dropout=dropout, sigma_init=sigma_init,
                                    sigma_min=sigma_min, sigma_max=sigma_max)

    def encode(self, data) -> torch.Tensor:
        x = self.proj(data.x.float())
        if self.dihedral:
            x = x + self.dihedral_features(data.pos)
        if self.rsa:
            x = torch.cat([x, data.rsa.unsqueeze(-1)], dim=-1)
        h = x
        if self.n_gnn:
            coords = data.pos[:, 1].clone()
            batch = getattr(data, 'batch', None)
            if batch is None:
                batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            for layer in self.gnn:
                h, coords, _ = layer(h, coords, data.edge_index, batch,
                                     edge_attr=data.edge_attr)
            h = torch.cat([x, h], dim=-1)
        return self.to_dec(self.enc_norm(h))

    def forward(self, data) -> Dict[str, torch.Tensor]:
        """One antigen. The decoder and the matching are both per antigen, so
        a batch is looped rather than padded; antigens here are 90-1200
        residues and padding to the longest would waste most of the compute."""
        h = self.encode(data)
        surface = data.rsa >= self.surface_rsa
        if not bool(surface.any()):          # degenerate chain: fall back to all
            surface = torch.ones_like(surface)
        out = self.decoder(h, data.pos[:, 1], surface)
        out['surface'] = surface
        out['residue_logit'] = readout(out['mask_logit'], out['conf_logit'])
        return out

    def get_config(self) -> dict:
        return dict(in_dim=self.proj[0].in_features, d_model=self.proj[0].out_features,
                    n_gnn=self.n_gnn, n_queries=self.decoder.n_queries,
                    rsa=self.rsa, dihedral=self.dihedral,
                    surface_rsa=self.surface_rsa)


class DenseHead(nn.Module):
    """The control the whole project now turns on: no queries, no regions.

    Same cached ESM-C embedding, same dihedral features, same RSA, same
    optional GNN, same training loop, same cluster-aware split, same surface-
    only evaluation -- and then one MLP scoring each residue independently.

    It separates the project in two. If this reaches EpiCoverBase's 0.3157, the region
    machinery on both sides is decoration and the finding is that a dense head
    on a strong PLM is enough. If it lands near 0.27, EpiCoverBase's overlapping cover
    is doing real work and EpiCover loses because 2-3 adaptive masks cover far
    too little.
    """

    def __init__(self, in_dim: int = 2560, d_model: int = 512, n_gnn: int = 0,
                 edge_dim: int = 32, dropout: float = 0.1, rsa: bool = True,
                 dihedral: bool = True, surface_rsa: float = 0.25,
                 n_head_layers: int = 2, activation: str = 'gelu'):
        super().__init__()
        self.rsa, self.dihedral, self.surface_rsa = rsa, dihedral, surface_rsa
        self.n_gnn = n_gnn
        self.proj = nn.Sequential(nn.Linear(in_dim, d_model),
                                  get_activation(activation), nn.Dropout(dropout))
        if dihedral:
            self.dihedral_features = DihedralFeatures(d_model)
        d_in = d_model + (1 if rsa else 0)
        self.gnn = nn.ModuleList()
        d_cur = d_in
        for _ in range(n_gnn):
            self.gnn.append(EGNNLayer(d_cur, d_model, d_model, edges_in_d=edge_dim,
                                      act_fn=get_activation(activation),
                                      dropout=dropout, dist_clamp=400.0,
                                      coord_norm=False))
            d_cur = d_model
        d_enc = d_in + (d_model if n_gnn else 0)
        layers, d = [nn.LayerNorm(d_enc)], d_enc
        for _ in range(n_head_layers):
            layers += [nn.Linear(d, d_model), get_activation(activation),
                       nn.Dropout(dropout)]
            d = d_model
        layers += [nn.Linear(d, 1)]
        self.head = nn.Sequential(*layers)

    def forward(self, data):
        x = self.proj(data.x.float())
        if self.dihedral:
            x = x + self.dihedral_features(data.pos)
        if self.rsa:
            x = torch.cat([x, data.rsa.unsqueeze(-1)], dim=-1)
        h = x
        if self.n_gnn:
            coords = data.pos[:, 1].clone()
            batch = getattr(data, 'batch', None)
            if batch is None:
                batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            for layer in self.gnn:
                h, coords, _ = layer(h, coords, data.edge_index, batch,
                                     edge_attr=data.edge_attr)
            h = torch.cat([x, h], dim=-1)
        surface = data.rsa >= self.surface_rsa
        if not bool(surface.any()):
            surface = torch.ones_like(surface)
        n = x.size(0)
        dev = x.device
        return dict(residue_logit=self.head(h).squeeze(-1), surface=surface,
                    mask_logit=torch.zeros(0, n, device=dev),
                    conf_logit=torch.zeros(0, device=dev),
                    sigma=torch.zeros(0, device=dev))

    def get_config(self) -> dict:
        return dict(in_dim=self.proj[0].in_features,
                    d_model=self.proj[0].out_features, n_gnn=self.n_gnn,
                    rsa=self.rsa, dihedral=self.dihedral,
                    surface_rsa=self.surface_rsa)
