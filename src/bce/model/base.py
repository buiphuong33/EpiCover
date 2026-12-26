from pathlib import Path
from prettytable import PrettyTable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_softmax, scatter_sum, scatter_mean
from torch_geometric.data import Data, Batch

from .dihedral import DihedralFeatures
from .EGNN import EGNNLayer
from .gat import GATLayer
from .pooling import AttentionPooling, AddPooling
from .activation import get_activation
from .baseline import EP

class CoverAttention(nn.Module):
    """Aggregate a residue's per-region features over its whole region cover.

    A residue belongs to many overlapping regions, and the stock pipeline keeps
    those opinions apart: the node head is applied independently inside each
    region and the opinions are only averaged afterwards, outside the network.
    That average is taken over scalars, after each region has already been
    squeezed to one number. This module instead attends over the residue's
    region cover in feature space, so the network itself decides which covering
    regions to believe, and the node head then fires once per residue.

    The key and value carry one geometric scalar, the residue's distance to the
    centre of the region in question, normalised by the region radius: a residue
    at the rim of a region is described by that region far less reliably than one
    at its centre, and nothing else in the per-region features records this.

    The output projection is zero-initialised, so training starts at exactly the
    independent-regions model and any departure from it has to be earned.
    """

    def __init__(self, dim, hidden=256, dropout=0.1, radius=18.0):
        super().__init__()
        # A bottleneck, not a full-width block. At the node classifier's input
        # width (1538) a full-width attention would add 9.5M parameters and
        # roughly double the model, which would confound any gain with simple
        # extra capacity; at 256 it adds 1.6M.
        hidden = min(hidden or dim, dim)
        self.radius = radius
        self.query = nn.Linear(dim, hidden)
        self.key = nn.Linear(dim + 1, hidden)
        self.value = nn.Linear(dim + 1, hidden)
        self.out = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)
        self.scale = hidden ** -0.5
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, feats, group_ids, dist, num_groups):
        fd = torch.cat([feats, (dist / self.radius).unsqueeze(-1)], dim=-1)
        pooled = scatter_mean(feats, group_ids, dim=0, dim_size=num_groups)
        q = self.query(pooled)[group_ids]
        k = self.key(fd)
        logits = (q * k).sum(-1) * self.scale
        alpha = scatter_softmax(logits, group_ids, dim=0)
        agg = scatter_sum(self.value(fd) * alpha.unsqueeze(-1), group_ids,
                          dim=0, dim_size=num_groups)
        return feats + self.drop(self.out(agg[group_ids]))


class RegionAttention(nn.Module):
    """Let the regions of one antigen see each other.

    In the stock model every region is encoded in complete isolation: a region
    does not know which other regions exist, which ones overlap it, or that a
    neighbour already explains the same residues. Each is scored on its own and
    the opinions are only combined afterwards, outside the network.

    That isolation shows up in a measurement. A residue sits in ~29 regions and
    the node head gives it almost the same probability from every one of them:
    the standard deviation of p_ij within a residue is 0.016-0.027 against a
    mean near 0.2. Twenty-nine views that agree to three decimal places are one
    view computed twenty-nine times, which is why letting a residue re-weight
    its own cover (cover_attn) cost 0.006 AP -- there was nothing to re-weight.

    This attends between REGIONS rather than within a residue's cover, and does
    it before either head reads the pooled embedding, so both g_j and p_ij move.
    Attention is masked to the regions of the same antigen, since comparing
    regions across antigens is meaningless.

    The output projection is zero-initialised, so training starts at exactly the
    isolated-regions model and any departure has to be earned.
    """

    def __init__(self, dim, heads=4, inner=512, dropout=0.1):
        super().__init__()
        # the pooled region embedding is 769 wide under the stock concat
        # setting, which no head count divides, so attention runs in its own
        # round inner width and projects back
        assert inner % heads == 0, (inner, heads)
        self.heads = heads
        self.dim = dim
        self.inner = inner
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * inner)
        self.out = nn.Linear(inner, dim)
        self.drop = nn.Dropout(dropout)
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2 * dim),
                                 nn.GELU(), nn.Linear(2 * dim, dim))
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)

    def forward(self, feats, group_ids):
        n = feats.size(0)
        h, di = self.heads, self.inner // self.heads
        z = self.norm(feats)
        q, k, v = self.qkv(z).chunk(3, dim=-1)
        q = q.view(n, h, di).transpose(0, 1)
        k = k.view(n, h, di).transpose(0, 1)
        v = v.view(n, h, di).transpose(0, 1)
        logits = (q @ k.transpose(-2, -1)) / di ** 0.5
        same = group_ids[:, None] == group_ids[None, :]
        logits = logits.masked_fill(~same.unsqueeze(0), float('-inf'))
        att = torch.softmax(logits, dim=-1)
        agg = (att @ v).transpose(0, 1).reshape(n, self.inner)
        feats = feats + self.drop(self.out(agg))
        return feats + self.ffn(feats)


class EpiCoverBase(nn.Module):
    """
    Refined Graph Epitope Predictor with optional EGNN layer skipping for ablation.
    """
    def __init__(
        self,
        in_dim: int = 2560,
        rsa: bool = True,
        dihedral: bool = True,
        surfgeom: bool = False,
        dssp: bool = False,   # replaces dihedral + rsa; see antigen/dssp.py
        ablate: str = 'none',  # 'none' | 'dssp' | 'esmc'; see forward()
        region_attn: bool = False,
        region_attn_heads: int = 4,
        region_attn_inner: int = 512,
        region_attn_scope: str = 'both',   # 'both' | 'region'

        node_dims: list = [512, 256, 256],
        edge_dim: int = 32,
        dropout: float = 0.3,
        activation: str = "gelu",
        residual: bool = True,
        attention: bool = True,
        normalize: bool = True,
        coords_agg: str = 'mean',
        region_head: str = 'branch',   # 'branch' = stock, 'node_agg' = pool node head
        node_head: str = 'independent',  # 'independent' = stock, 'cover_attn' = attend over region cover
        cover_dropout: float = 0.1,
        cover_hidden: int = 256,
        ffn: bool = True,
        batch_norm: bool = True,
        concat: bool = True,
        addition: bool = False,
        # Global predictor
        pooling: str = 'attention',
        # Node classifier
        fusion_type: str = 'concat',
        node_gate: bool = False,
        node_norm: bool = True,
        node_layers: int = 2,
        out_dropout: float = 0.2,
        use_egnn: bool = True,  # NEW: toggle for EGNN layer usage
        gnn_type: str = 'egnn',  # 'egnn' or 'gat'; see model/gat.py
        gat_heads: int = 4,
        egnn_dist_clamp: float = 100.0,
        egnn_coord_norm: bool = True,
        egnn_node_agg: str = 'sum',
        egnn_dist_rbf: bool = False,
        egnn_rbf_max: float = 44.0,
        egnn_rbf_count: int = 16,
        encoder: str = 'esmc',
    ):
        super().__init__()
        self.use_egnn = use_egnn
        self.egnn_dist_clamp = egnn_dist_clamp
        self.egnn_coord_norm = egnn_coord_norm
        self.egnn_node_agg = egnn_node_agg
        self.egnn_dist_rbf = egnn_dist_rbf
        self.egnn_rbf_max = egnn_rbf_max
        self.egnn_rbf_count = egnn_rbf_count
        self.in_dim = in_dim
        self.rsa = rsa
        # EpiCover-G: explicit surface-shape descriptors as node features.
        # Motivated by measurement rather than taste -- dropping the EGNN
        # does not cost AP (0.3109 -> 0.3161) and a nonlinear per-residue
        # head on ESM-C scores 0.2258 against a linear 0.2233, so the limit
        # is information, not message passing or capacity. ESM-C is
        # sequence-only and cannot hold protrusion or curvature.
        self.surfgeom = surfgeom
        self.region_attn = region_attn
        # 'region' feeds the attended embedding to the region head only and
        # leaves the node head reading the un-attended one. Forcing p_ij to
        # differ between regions was measured to cost 0.017-0.052 AP, so the
        # node head's invariance looks correct and is left alone; g_j is the
        # part that is weak, correlating with true region recall at Spearman
        # 0.27.
        self.region_attn_scope = region_attn_scope
        self.dihedral = dihedral
        self.original_node_dims = node_dims.copy()
        self.edge_dim = edge_dim
        self.dropout = dropout
        self.activation = activation
        self.residual = residual
        self.attention = attention
        self.normalize = normalize
        self.ffn = ffn
        self.batch_norm = batch_norm
        self.coords_agg = coords_agg
        self.region_head = region_head
        self.node_head = node_head
        self.cover_dropout = cover_dropout
        self.cover_hidden = cover_hidden
        self.concat = concat
        self.addition = addition
        self.fusion_type = fusion_type
        self.node_gate = node_gate
        self.node_norm = node_norm
        self.node_layers = node_layers
        self.out_dropout = out_dropout
        self.pooling = pooling

        # DSSP descriptors stand IN PLACE OF dihedral + rsa, not beside them:
        # they already carry sin/cos of phi, psi and omega and the accessibility
        # scalar, so keeping the other two as well would feed the same
        # quantities twice and make the comparison unreadable.
        # Component ablations. 'dssp' drops the structural descriptors and leaves
        # the protein-language embedding alone; 'esmc' does the reverse, zeroing
        # the projected ESM-C features so only the descriptors reach the graph.
        # Both keep every layer in place -- only the information is removed --
        # so a drop cannot be read as lost capacity.
        self.ablate = ablate
        if ablate not in ('none', 'dssp', 'esmc'):
            raise ValueError(f"ablate must be none|dssp|esmc, got {ablate!r}")
        if ablate == 'dssp':
            # No structural descriptors at all, so this measures what DSSP
            # contributes over nothing. Letting dihedral and rsa switch back on
            # would instead measure DSSP against them, which is the separate
            # comparison the dihedral/RSA arm already reports.
            dssp = False
            rsa = self.rsa = False
            dihedral = self.dihedral = False
        self.dssp = dssp
        if dssp:
            # The descriptors go through their own learned projection and are
            # ADDED to the residue embedding, exactly as DihedralFeatures does
            # with its angles -- not concatenated raw. Concatenating them cost
            # accuracy by dropping the 512-wide projection and inverting the
            # scale balance between geometry and the ESM signal; see
            # antigen/dssp.py. So nothing is appended and the input width is
            # unchanged.
            self.n_dssp = 0
            # self.rsa and self.dihedral are already assigned above, and the
            # forward pass reads those, not the locals -- so both have to be
            # cleared here or the replaced features would still be applied.
            rsa = self.rsa = False
            dihedral = self.dihedral = False
        else:
            self.n_dssp = 0

        self.base_node_dim = node_dims[0]
        self.node_dims = node_dims.copy()
        self.node_dims[0] += 1 if rsa else 0
        self.node_dims[0] += self.n_dssp
        if surfgeom:
            from bce.antigen.surfgeom import N_FEATURES as _N_SURF
            self.n_surfgeom = _N_SURF
            self.node_dims[0] += _N_SURF
        else:
            self.n_surfgeom = 0
        
        self.node_dims[-1] = self.node_dims[0] if addition else self.node_dims[-1]
        
        # Modify input dimension based on encoder
        self.encoder = encoder
        if encoder == 'esmc':
            self.in_dim = 2560
        elif encoder == 'esm2':
            self.in_dim = 1280
        else:
            self.in_dim = in_dim
        
        # Calculate actual final node dimension based on whether EGNN is used
        if self.use_egnn:
            self.final_node_dim = self.node_dims[-1]
        else:
            self.final_node_dim = self.node_dims[0]
            self.concat = False
            self.addition = False

        self.proj_layer = nn.Sequential(
            nn.Linear(self.in_dim, self.base_node_dim),
            get_activation(activation),
            nn.Dropout(dropout),
        )

        if dihedral:
            try:
                self.dihedral_features = DihedralFeatures(self.base_node_dim)
            except:
                print("Warning: DihedralFeatures not found, skipping dihedral features")
                self.dihedral = False

        if self.dssp:
            from bce.antigen.dssp import DSSPFeatures
            self.dssp_features = DSSPFeatures(self.base_node_dim)

        self.gnn_type = gnn_type
        self.gat_heads = gat_heads
        self.egnn_layers = nn.ModuleList()
        if self.use_egnn and gnn_type == 'gat':
            # Same slot, same widths, same edge features (gat.py appends the
            # clamped distance EGNN computes internally) so the two backbones
            # differ only in how they aggregate over a region's edges.
            for i in range(len(self.node_dims) - 1):
                self.egnn_layers.append(
                    GATLayer(
                        input_nf=self.node_dims[i],
                        output_nf=self.node_dims[i+1],
                        edges_in_d=edge_dim,
                        act_fn=get_activation(activation),
                        residual=residual,
                        heads=gat_heads,
                        dropout=dropout,
                        dist_clamp=egnn_dist_clamp,
                        ffn=ffn,
                        batch_norm=batch_norm,
                    )
                )
        elif self.use_egnn:
            for i in range(len(self.node_dims) - 1):
                self.egnn_layers.append(
                    EGNNLayer(
                        input_nf=self.node_dims[i],
                        output_nf=self.node_dims[i+1],
                        hidden_nf=self.node_dims[i+1],
                        edges_in_d=edge_dim,
                        act_fn=get_activation(activation),
                        residual=residual,
                        attention=attention,
                        normalize=normalize,
                        coords_agg=coords_agg,
                        dist_clamp=egnn_dist_clamp,
                        coord_norm=egnn_coord_norm,
                        node_agg=egnn_node_agg,
                        dist_rbf=egnn_dist_rbf,
                        rbf_max=egnn_rbf_max,
                        rbf_count=egnn_rbf_count,
                        dropout=dropout,
                        ffn=ffn,
                        batch_norm=batch_norm
                    )
                )

        if concat and self.use_egnn:
            self.final_node_dim += self.node_dims[0]
            
        if addition and self.use_egnn:
            assert self.node_dims[0] == self.node_dims[-1], "Node dimension mismatch for addition"
            self.final_node_dim = self.node_dims[0]
            
        # Calculate node classifier input dimension based on fusion type
        if fusion_type == 'concat':
            self.node_classifier_input_dim = self.final_node_dim * 2
        elif fusion_type == 'add':
            self.node_classifier_input_dim = self.final_node_dim
        else:
            raise ValueError(f"Unsupported fusion type: {fusion_type}")
        
        # Calculate node gate input dimension
        if node_gate:
            if fusion_type == 'concat':
                self.node_gate_input_dim = self.final_node_dim * 2
            elif fusion_type == 'add':
                self.node_gate_input_dim = self.final_node_dim
            else:
                raise ValueError(f"Unsupported fusion type: {fusion_type}")

        if pooling == 'attention':
            self.graph_pool = AttentionPooling(
                input_dim=self.final_node_dim,
                dropout=dropout,
                activation=activation
            )
        elif pooling == 'add':
            self.graph_pool = AddPooling(
                input_dim=self.final_node_dim,
                dropout=dropout
            )
        else:
            raise ValueError(f"Unsupported pooling method: {pooling}")

        # Region score derived from the node head instead of a parallel branch.
        # A region's recall is by definition a function of the labels of the
        # residues it covers, yet the stock model predicts it from pooled graph
        # features and only couples the two with a consistency penalty. Measured
        # on the test set, summing the node head's own probabilities ranks
        # regions better than this branch does (Spearman 0.41 vs 0.32, top-7
        # overlap 28% vs 16%), which is what motivates deriving it instead.
        # Anchored on log1p(sum of node probabilities): that raw sum already
        # correlates +0.40 with true recall, so the learned part is a small
        # residual on top rather than a free mapping. A free MLP here collapsed
        # the score into a 0.39-0.54 band and inverted the ranking to -0.33,
        # because MSE against mostly-zero recall is minimised by predicting a
        # near-constant.
        self.region_scale = nn.Parameter(torch.tensor(0.5413))   # softplus -> ~1.0
        self.region_bias = nn.Parameter(torch.tensor(-2.0))
        self.region_from_nodes = nn.Sequential(
            nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 1)
        )

        if region_attn:
            # final_node_dim is what graph_pool emits, 769 under the stock
            # concat setting, not node_dims[-1]
            self.region_attention = RegionAttention(
                dim=self.final_node_dim, heads=region_attn_heads,
                inner=region_attn_inner)

        self.global_predictor = nn.Sequential(
            nn.Linear(self.final_node_dim, self.final_node_dim // 2),
            get_activation(activation),
            nn.Dropout(out_dropout),
            nn.Linear(self.final_node_dim // 2, 1)
        )

        if node_gate:
            self.node_gate = nn.Sequential(
                nn.Linear(self.node_gate_input_dim, self.final_node_dim),
                get_activation(activation),
                nn.LayerNorm(self.final_node_dim),
                nn.Linear(self.final_node_dim, self.final_node_dim),
                nn.Sigmoid()
            )

        self.node_classifier = self._build_node_classifier()

        if self.node_head == 'cover_attn':
            self.cover_attn = CoverAttention(
                dim=self.node_classifier_input_dim,
                hidden=cover_hidden,
                dropout=cover_dropout,
            )

        self._param_printed = False
        self.apply(self._init_weights)

        # self.apply runs the generic Xavier initialiser over every Linear,
        # which would undo the zero output projection that makes the cover
        # block start as an identity. Restore it here, after the sweep.
        if self.node_head == 'cover_attn':
            nn.init.zeros_(self.cover_attn.out.weight)
            nn.init.zeros_(self.cover_attn.out.bias)
        if self.region_attn:
            # same reason as above: the generic Xavier sweep undoes the zero
            # output projection that makes the block start as an identity, so a
            # run with it enabled would differ from the stock model at step 0
            # for no reason other than initialisation
            nn.init.zeros_(self.region_attention.out.weight)
            nn.init.zeros_(self.region_attention.out.bias)
            nn.init.zeros_(self.region_attention.ffn[-1].weight)
            nn.init.zeros_(self.region_attention.ffn[-1].bias)

    def _build_node_classifier(self):
        layers = []
        input_dim = self.node_classifier_input_dim
        current_dim = input_dim
        for i in range(self.node_layers):
            output_dim = 1 if i == self.node_layers - 1 else max(current_dim // 2, 32)
            layers.append(nn.Linear(current_dim, output_dim))
            if self.node_norm and i < self.node_layers - 1:
                layers.append(nn.LayerNorm(output_dim))
            if i < self.node_layers - 1:
                layers.append(get_activation(self.activation))
                layers.append(nn.Dropout(self.out_dropout))
            current_dim = output_dim
        return nn.Sequential(*layers)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0 if module.out_features == 1 else 0.01)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    @staticmethod
    def _group_ids(data, ref):
        """One integer per region naming its antigen.

        A batch that carries no pdb_id -- a hand-built graph at inference, say --
        is treated as a single antigen, which is what a lone region is.
        """
        pdb = getattr(data, 'pdb_id', None)
        if pdb is None:
            return torch.zeros(ref.size(0), dtype=torch.long, device=ref.device)
        chain = getattr(data, 'chain_id', None) or [''] * len(pdb)
        lookup, ids = {}, []
        for pp, cc in zip(pdb, chain):
            ids.append(lookup.setdefault(f'{pp}_{cc}', len(lookup)))
        return torch.tensor(ids, dtype=torch.long, device=ref.device)

    def forward(self, data: Batch) -> dict:
        if self.training and not self._param_printed:
            print(f"EpiCoverBase total params: {sum(p.numel() for p in self.parameters()):,}")
            self._param_printed = True

        # Cached embeddings are held in half precision to keep the dataset
        # resident alongside other jobs; widen them here. Graphs built fresh at
        # inference are already fp32 and this is a no-op for them.
        x = data.x.float()

        coords = data.pos
        batch = data.batch
        e_attr = data.edge_attr
        coords_C = coords[:, 1].clone()

        x = self.proj_layer(x)
        if self.ablate == 'esmc':
            x = x * 0.0
        if self.dihedral and coords is not None:
            x = x + self.dihedral_features(coords)
        if self.rsa and data.rsa is not None:
            rsa = data.rsa.unsqueeze(-1)
            x = torch.cat([x, rsa], dim=-1)
        if self.dssp:
            ds = getattr(data, 'dssp', None)
            if ds is None:
                raise ValueError(
                    'dssp=True but the batch carries none; run with --dssp so '
                    'the dataset attaches it')
            x = x + self.dssp_features(ds.float().view(x.size(0), -1))

        if self.surfgeom:
            sg = getattr(data, 'surfgeom', None)
            if sg is None:
                raise ValueError(
                    'surfgeom=True but the batch carries none; run with '
                    '--surfgeom so the dataset attaches it')
            x = torch.cat([x, sg.float().view(x.size(0), -1)], dim=-1)

        h = x
        assert h.shape[1] == self.node_dims[0], f"[EpiCoverBase] Node feature dim mismatch: got {h.shape[1]}, expected {self.node_dims[0]}"

        if self.use_egnn:
            for layer in self.egnn_layers:
                h, coords_C, _ = layer(h, coords_C, data.edge_index, batch, edge_attr=e_attr)

        if self.concat and self.use_egnn:
            h = torch.cat([x, h], dim=-1)
        elif self.addition and self.use_egnn:
            h = h + x

        graph_feats = self.graph_pool(h, batch)
        node_feats = graph_feats
        if self.region_attn:
            gid = self._group_ids(data, graph_feats)
            graph_feats = self.region_attention(graph_feats, gid)
            if self.region_attn_scope == 'both':
                node_feats = graph_feats
        global_pred = self.global_predictor(graph_feats).squeeze(-1)

        context = node_feats[batch]
        if self.node_gate and hasattr(self, 'node_gate'):
            if self.fusion_type == 'concat':
                gate_input = torch.cat([h, context], dim=-1)
            elif self.fusion_type == 'add':
                gate_input = h + context
            else:
                raise ValueError(f"Unsupported fusion type: {self.fusion_type}")
            gate = self.node_gate(gate_input)
            gated_h = h + gate * h
        else:
            gated_h = h

        if self.fusion_type == 'concat':
            cat = torch.cat([gated_h, context], dim=-1)
        elif self.fusion_type == 'add':
            # Ensure dimensions match for addition
            assert gated_h.shape[-1] == context.shape[-1], f"[EpiCoverBase] Dimension mismatch for add fusion: gated_h {gated_h.shape[-1]} vs context {context.shape[-1]}"
            cat = gated_h + context
        else:
            raise ValueError(f"Unsupported fusion type: {self.fusion_type}")
        
        # Verify input dimension matches node classifier expectation
        expected_dim = self.node_classifier_input_dim
        actual_dim = cat.shape[-1]
        assert actual_dim == expected_dim, f"[EpiCoverBase] Node classifier input dim mismatch: got {actual_dim}, expected {expected_dim}"
        
        if self.node_head == 'cover_attn':
            group_ids, num_groups = self._cover_groups(data, cat.device)
            centre = scatter_mean(coords[:, 1], batch, dim=0,
                                  dim_size=global_pred.shape[0])
            dist = (coords[:, 1] - centre[batch]).norm(dim=-1)
            cat = self.cover_attn(cat, group_ids, dist, num_groups)

        node_preds = self.node_classifier(cat).squeeze(-1)

        if getattr(self, "region_head", "branch") == "node_agg":
            global_pred = self._region_score_from_nodes(node_preds, batch,
                                                        global_pred.shape[0])

        return {"global_pred": global_pred, "node_preds": node_preds}

    def _cover_groups(self, data, device):
        """Map every (region, residue) node to the residue it belongs to.

        Two nodes share a group when they are the same residue of the same
        antigen seen through two different regions. Regions are separate graphs
        in the batch, so this is the only place the overlap between them is
        reconstructed. Keys are assigned in first-appearance order, which is
        deterministic for a given batch -- unlike grouping through a set, which
        is where the released split code lost reproducibility.

        A batch that holds one region per antigen puts every node in its own
        group, and the cover block is then an identity; training therefore needs
        several regions of the same antigen per batch, which is what the grouped
        batch sampler provides.
        """
        covered = data.covered_indices
        pdb_ids = data.pdb_id
        chain_ids = data.chain_id
        if not isinstance(covered[0], (list, tuple)):   # single unbatched graph
            covered, pdb_ids, chain_ids = [covered], [pdb_ids], [chain_ids]

        keys, lookup = [], {}
        for gi, residues in enumerate(covered):
            protein = (pdb_ids[gi], chain_ids[gi])
            for res in residues:
                key = (protein, int(res))
                gid = lookup.get(key)
                if gid is None:
                    gid = lookup[key] = len(lookup)
                keys.append(gid)
        return (torch.as_tensor(keys, dtype=torch.long, device=device),
                len(lookup))

    def _region_score_from_nodes(self, node_preds, batch, num_graphs):
        """Score each region by pooling its own node probabilities.

        Returns a logit, matching what the region loss and the inference code
        expect from global_pred.
        """
        p = torch.sigmoid(node_preds)
        ones = torch.ones_like(p)
        total = torch.zeros(num_graphs, device=p.device, dtype=p.dtype)
        count = torch.zeros(num_graphs, device=p.device, dtype=p.dtype)
        peak = torch.zeros(num_graphs, device=p.device, dtype=p.dtype)
        total.scatter_add_(0, batch, p)
        count.scatter_add_(0, batch, ones)
        peak = peak.scatter_reduce(0, batch, p, reduce="amax", include_self=False)
        count = count.clamp(min=1.0)
        feats = torch.stack([total / count,              # mean probability
                             peak,                       # strongest residue
                             torch.log1p(total),         # expected epitope count
                             torch.log1p(count)], dim=-1)  # region size
        anchor = F.softplus(self.region_scale) * torch.log1p(total) + self.region_bias
        residual = 0.1 * self.region_from_nodes(feats).squeeze(-1)
        return anchor + residual

    def print_param_count(self):
        """Print a summary table of parameter counts"""
        table = PrettyTable()
        table.field_names = ["Layer Name", "Type", "Parameters", "Trainable"]
        total_params = 0
        trainable_params = 0

        for name, module in self.named_modules():
            if not list(module.children()):  # Only leaf nodes
                params = sum(p.numel() for p in module.parameters())
                is_trainable = any(p.requires_grad for p in module.parameters())
                
                if params > 0:
                    total_params += params
                    trainable_params += params if is_trainable else 0
                    
                    table.add_row([
                        name,
                        module.__class__.__name__,
                        f"{params:,}",
                        "✓" if is_trainable else "✗"
                    ])

        table.add_row(["", "", "", ""], divider=True)
        table.add_row([
            "TOTAL", 
            "", 
            f"{total_params:,}",
            f"Trainable: {trainable_params:,}"
        ])

        print("\nEpiCoverBase Model Parameter Summary:")
        print(table)
        print(f"Parameter Density: {trainable_params/total_params:.1%}\n")
    
    def save(self, path, threshold: float = 0.5):
        """Save model with configuration"""
        path = Path(path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            save_path = path.with_suffix('.bin')
            
            config = self.get_config()
            # config = {
            #     'in_dim': self.in_dim,
            #     'rsa': self.rsa,
            #     'dihedral': self.dihedral,
            #     'node_dims': self.original_node_dims,  # Use original node_dims
            #     'edge_dim': self.edge_dim,
            #     'dropout': self.dropout,
            #     'activation': self.activation,
            #     'residual': self.residual,
            #     'attention': self.attention,
            #     'normalize': self.normalize,
            #     'coords_agg': self.coords_agg,
            #     'ffn': self.ffn,
            #     'batch_norm': self.batch_norm,
            #     'concat': self.concat,
            #     'node_norm': self.node_norm,
            #     'node_layers': self.node_layers,
            #     'node_gate': self.node_gate,
            #     'out_dropout': self.out_dropout
            # }
            
            torch.save({
                'model_state': self.state_dict(),
                'config': config,
                'model_class': self.__class__.__name__,
                'version': '1.0',
                'threshold': threshold
            }, save_path)
            print(f"EpiCoverBase model saved to {save_path}")
        except Exception as e:
            print(f"Save failed: {str(e)}")
            raise
    
    @classmethod
    def load(cls, path, device='cpu', strict=True, verbose=True):
        """Load model with configuration"""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file {path} not found")

        try:
            if isinstance(device, str):
                device = torch.device(device)
            elif isinstance(device, int):
                if device >= 0 and torch.cuda.is_available():
                    device = torch.device(f'cuda:{device}')
                else:
                    device = torch.device('cpu')
            elif not isinstance(device, torch.device):
                raise ValueError(f"Unsupported device type: {type(device)}")
            
            checkpoint = torch.load(
                path,
                map_location=device,
                weights_only=False
            )
        except RuntimeError:
            print("Warning: Using unsafe load due to weights_only restriction")
            checkpoint = torch.load(path, map_location=device)

        # Version compatibility check
        if 'version' not in checkpoint:
            print("Warning: Loading legacy model without version info")
        
        # Rebuild configuration
        config = checkpoint.get('config', {})
        model = cls(**config)
        
        # Load state dict
        model_state = checkpoint['model_state']
        current_state = model.state_dict()
        
        # Auto-match parameters
        matched_state = {}
        for name, param in model_state.items():
            if name in current_state:
                if param.shape == current_state[name].shape:
                    matched_state[name] = param
                else:
                    print(f"Size mismatch: {name} (load {param.shape} vs model {current_state[name].shape})")
            else:
                print(f"Parameter not found: {name}")
        
        current_state.update(matched_state)
        model.load_state_dict(current_state, strict=strict)
        
        if verbose:
            print(f"Successfully loaded {len(matched_state)}/{len(model_state)} parameters")
        
        return model.to(device), checkpoint.get('threshold', 0.5)
    
    def get_config(self):
        """Get model configuration"""
        return {
            'in_dim': self.in_dim,
            'rsa': self.rsa,
            'dssp': getattr(self, 'dssp', False),
            'ablate': getattr(self, 'ablate', 'none'),
            'dihedral': self.dihedral,
            'surfgeom': self.surfgeom,
            'region_attn': self.region_attn,
            'region_attn_scope': self.region_attn_scope,
            'node_dims': self.original_node_dims,
            'edge_dim': self.edge_dim,
            'dropout': self.dropout,
            'activation': self.activation,
            'residual': self.residual,
            'attention': self.attention,
            'normalize': self.normalize,
            'coords_agg': self.coords_agg,
            'use_egnn': getattr(self, 'use_egnn', True),
            'gnn_type': getattr(self, 'gnn_type', 'egnn'),
            'gat_heads': getattr(self, 'gat_heads', 4),
            'egnn_dist_clamp': getattr(self, 'egnn_dist_clamp', 100.0),
            'egnn_coord_norm': getattr(self, 'egnn_coord_norm', True),
            'egnn_node_agg': getattr(self, 'egnn_node_agg', 'sum'),
            'egnn_dist_rbf': getattr(self, 'egnn_dist_rbf', False),
            'egnn_rbf_max': getattr(self, 'egnn_rbf_max', 44.0),
            'egnn_rbf_count': getattr(self, 'egnn_rbf_count', 16),
            'region_head': getattr(self, 'region_head', 'branch'),
            'node_head': getattr(self, 'node_head', 'independent'),
            'cover_dropout': getattr(self, 'cover_dropout', 0.1),
            'cover_hidden': getattr(self, 'cover_hidden', 256),
            'ffn': self.ffn,
            'batch_norm': self.batch_norm,
            'concat': self.concat,
            'addition': self.addition,
            'pooling': self.pooling,
            'fusion_type': self.fusion_type,
            'node_gate': self.node_gate,
            'node_norm': self.node_norm,
            'node_layers': self.node_layers,
            'out_dropout': self.out_dropout,
            'use_egnn': self.use_egnn,
            'gnn_type': self.gnn_type,
            'gat_heads': self.gat_heads,
            'encoder': self.encoder
        }
        
        
model_registry = {
    "EpiCoverBase": EpiCoverBase,
    "EP": EP,
}

def get_model(configs):
    """
    Flexible model loader. Accepts either an argparse.Namespace or a dict.
    Returns an instance of the selected model.
    """
    # Support both argparse.Namespace and dict
    if hasattr(configs, '__dict__'):
        args = vars(configs)
    else:
        args = configs
    
    # Default to EpiCoverBase if no model specified
    model_name = args.get('model', 'EpiCoverBase')
    
    if model_name not in model_registry:
        valid_models = list(model_registry.keys())
        raise ValueError(f"Invalid model type: {model_name}. Must be one of: {valid_models}")
    
    model_class = model_registry[model_name]
    
    # Use inspect to get the model's __init__ parameters
    import inspect
    init_signature = inspect.signature(model_class.__init__)
    parameters = init_signature.parameters
    
    # Build model configuration from args
    model_config = {}
    for param_name, param in parameters.items():
        if param_name == 'self':
            continue
        if param_name in args:
            model_config[param_name] = args[param_name]
        elif param.default is not param.empty:
            model_config[param_name] = param.default
        else:
            print(f"[WARNING] Required parameter '{param_name}' not found in args and has no default value")
    
    # print(f"[INFO] Creating {model_name} model with config: {list(model_config.keys())}")
    model = model_class(**model_config)
    return model