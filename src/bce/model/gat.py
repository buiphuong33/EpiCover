"""A GAT layer that drops into the slot EpiCoverBase gives its EGNN layers.

Why this is worth measuring. Removing the EGNN entirely is not a clean win: it
raises AUPRC (+0.0086, 5/5 splits) but costs AUROC (-0.0034, 0/5 splits,
p = 0.018) and MCC (-0.0116, 4/5), measured in
`experiments/results/noegnn_5splits.json`. So the geometric backbone does carry
something, and it carries it exactly where soft-cover scoring also pays off --
at the operating point. The question this layer asks is whether that
contribution needs equivariant message passing with coordinate updates, or
whether plain attention over the same edges recovers it.

The comparison is kept honest on edge information. EGNN computes a clamped
squared distance internally from the coordinates; a bare GAT would never see
it, so swapping one for the other would really be measuring "with geometry" vs
"without geometry" again rather than EGNN vs GAT. This layer therefore appends
the same clamped, normalised squared distance to the edge features, so both
backbones read the same geometry and differ only in how they aggregate it.

What it deliberately does NOT do: update coordinates. Coordinate updates are
EGNN's, and a GAT has no equivariant channel to put them in. Coordinates pass
through untouched, which also sidesteps the InstanceNorm defect measured on the
EGNN coordinate path.
"""
import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, InstanceNorm


class GATLayer(nn.Module):
    """Call-compatible with EGNNLayer: (h, coords, edge_index, batch, edge_attr).

    GATv2 rather than GAT: the original formulation's attention is static, in
    that the ranking of neighbours is independent of the query node, which is a
    poor fit here because a region is a complete graph and every node sees every
    other one.
    """

    def __init__(self, input_nf, output_nf, hidden_nf=None,
                 edges_in_d=0, act_fn=nn.SiLU(), residual=True, heads=4,
                 dropout=0.0, dist_clamp=400.0, ffn=False, batch_norm=True,
                 **unused):
        super().__init__()
        assert output_nf % heads == 0, (
            f"output_nf {output_nf} must be divisible by heads {heads}")
        self.residual = residual and input_nf == output_nf
        self.dist_clamp = dist_clamp
        # +1 for the clamped distance appended in forward
        self.edge_dim = edges_in_d + 1

        self.conv = GATv2Conv(input_nf, output_nf // heads, heads=heads,
                              concat=True, edge_dim=self.edge_dim,
                              dropout=dropout, add_self_loops=False)
        # Regions are complete graphs, so every node already attends to every
        # other one; a self-loop would only add a redundant term.
        self.act = act_fn
        # InstanceNorm, matching what EGNNLayer uses for its node features, NOT
        # nn.BatchNorm1d. BatchNorm keeps running statistics, so a single batch
        # carrying a non-finite activation poisons them permanently: training
        # then looks healthy (batch statistics) while every eval-mode forward
        # returns NaN. That is exactly what the first GAT run did -- the four
        # running_mean/running_var buffers came back 256/256 NaN while every
        # learned weight was clean. InstanceNorm normalises each graph with its
        # own statistics in both modes and keeps no buffers, so train and eval
        # cannot diverge. It also keeps the backbone comparison on normalisation
        # like for like.
        self.norm = InstanceNorm(output_nf, affine=True) if batch_norm else None
        self.drop = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(output_nf, 2 * output_nf), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(2 * output_nf, output_nf),
        ) if ffn else None

    def _edge_geometry(self, coords, edge_index):
        """The clamped squared distance EGNN builds internally, as an edge feature."""
        d2 = (coords[edge_index[0]] - coords[edge_index[1]]).pow(2).sum(-1, keepdim=True)
        return (d2.clamp(max=self.dist_clamp) / self.dist_clamp)

    def forward(self, h, coords, edge_index, batch, edge_attr=None):
        geo = self._edge_geometry(coords, edge_index)
        ea = geo if edge_attr is None else torch.cat([edge_attr.float(), geo], dim=-1)

        out = self.conv(h, edge_index, edge_attr=ea)
        if self.norm is not None:
            out = self.norm(out, batch)
        out = self.drop(self.act(out))
        if self.residual:
            out = out + h
        if self.ffn is not None:
            out = out + self.ffn(out)
        # coords are returned unchanged; the third slot matches EGNNLayer's
        # (h, coords, edge_attr) return so callers need no branch
        return out, coords, edge_attr
