import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter
from torch_geometric.nn import InstanceNorm

class EGNNLayer(nn.Module):
    """
    EGNN layer with optional feed forward network and batch normalization.
    
    Args:
        input_nf: Number of input node features
        output_nf: Number of output node features
        hidden_nf: Number of hidden features
        edges_in_d: Number of input edge features
        act_fn: Activation function
        residual: Whether to use residual connections
        attention: Whether to use attention mechanism for edge features
        normalize: Whether to normalize coordinates
        coords_agg: Aggregation method for coordinates (mean, sum, max, min)
        tanh: Whether to use tanh activation for coordinate updates
        dropout: Dropout rate
        ffn: Whether to use feed forward network
        batch_norm: Whether to use batch normalization
    """
    def __init__(self, input_nf, output_nf, hidden_nf,
                 edges_in_d=0, act_fn=nn.SiLU(),
                 residual=True, attention=False, normalize=False,
                 coords_agg='mean', tanh=False, dropout=0.0, dist_clamp=100.0,
                 coord_norm=True, node_agg='sum',
                 ffn=False, batch_norm=True, dist_rbf=False, rbf_max=44.0,
                 rbf_count=16):
        super().__init__()
        self.input_nf = input_nf
        self.output_nf = output_nf
        self.hidden_nf = hidden_nf
        self.residual = residual
        self.attention = attention
        self.normalize = normalize
        self.coords_agg = coords_agg
        self.dist_clamp = dist_clamp
        # The coordinates here are a fixed crystallographic input, not a
        # quantity the model predicts, so normalising them is inherited from
        # EGNN settings where they are an output. Measured on the trained
        # model, InstanceNorm on the coordinates collapses squared distances
        # from a median of 281 to 5.4 after the first layer, which puts every
        # edge below `dist_clamp` and so disables the distance cap -- and with
        # it the geometric span -- in every layer but the first.
        self.coord_norm = coord_norm
        # Regions are complete graphs of 19 to 41 nodes, so a sum over
        # incident edges scales with region size by about 2.2x.
        self.node_agg = node_agg
        self.dist_rbf = dist_rbf
        self.rbf_count = rbf_count
        if dist_rbf:
            # Centres span the measured edge-length range rather than the 20A
            # of the cached static edge features, so nothing saturates at the
            # top end. sigma is the centre spacing, which makes neighbouring
            # basis functions cross near half height.
            self.register_buffer('rbf_mu',
                                 torch.linspace(0.0, rbf_max, rbf_count).view(1, -1))
            self.rbf_sigma = rbf_max / rbf_count
        self.tanh = tanh
        self.epsilon = 1e-8
        self.dropout = dropout
        self.ffn = ffn
        self.batch_norm = batch_norm

        # Edge MLP
        in_edge = input_nf*2 + (rbf_count if dist_rbf else 1) + edges_in_d
        self.edge_mlp = nn.Sequential(
            nn.Linear(in_edge, hidden_nf),
            act_fn, nn.Dropout(dropout),
            nn.Linear(hidden_nf, hidden_nf),
            act_fn, nn.Dropout(dropout),
        )
        if attention:
            self.att_mlp = nn.Sequential(nn.Linear(hidden_nf,1), nn.Sigmoid())

        # Coord MLP
        layer = nn.Linear(hidden_nf,1, bias=False)
        nn.init.xavier_uniform_(layer.weight, gain=0.001)
        coord_blocks = [nn.Linear(hidden_nf, hidden_nf), act_fn,
                        nn.Dropout(dropout), layer]
        if tanh: coord_blocks.append(nn.Tanh())
        self.coord_mlp = nn.Sequential(*coord_blocks)

        # Node MLP
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_nf + input_nf, hidden_nf),
            act_fn, nn.Dropout(dropout),
            nn.Linear(hidden_nf, output_nf),
        )

        # per-graph normalization
        if batch_norm:
            self.norm_node = InstanceNorm(output_nf, affine=True)
            self.norm_coord = InstanceNorm(3, affine=True)

        # FFN
        if ffn:
            self.ff1 = nn.Linear(output_nf, output_nf*2)
            self.ff2 = nn.Linear(output_nf*2, output_nf)
            self.act_ff = act_fn
            self.drop_ff = nn.Dropout(dropout)
            if batch_norm:
                self.norm_ff1 = InstanceNorm(output_nf, affine=True)
                self.norm_ff2 = InstanceNorm(output_nf, affine=True)

    def coord2radial(self, edge_index, coord):
        row, col = edge_index
        diff = coord[row] - coord[col]
        dist2 = (diff**2).sum(dim=-1, keepdim=True)

        if self.dist_rbf:
            # A single clamped scalar cannot represent this graph's geometry.
            # Measured over 341,820 edges of 400 regions: median length 16.5A,
            # p90 26.2A, longest 43.7A. dist_clamp=100 (10A) collapses 82.4% of
            # edges onto one value and dist_clamp=400 (20A) still collapses
            # 31.7%, so every pair beyond the cap looks identical to the layer.
            # An RBF basis over the full range separates them. It remains a
            # function of distance alone, so E(3) equivariance is untouched.
            dist = dist2.clamp(min=self.epsilon).sqrt()
            radial = torch.exp(-((dist - self.rbf_mu) / self.rbf_sigma) ** 2)
            if self.normalize:
                # Normalise by the true distance, not a clamped one: under
                # dist_clamp the direction vectors of all long edges were
                # scaled by the cap instead of their own length.
                diff = diff / (dist.detach() + self.epsilon)
                diff = torch.where(torch.isfinite(diff), diff, torch.zeros_like(diff))
            return radial, diff

        # Clamp distance to prevent extreme values
        # 100 means 10A. On this data 85% of edges are longer than that, so the
        # radial feature saturates across most of the graph and the layer loses
        # the geometry it exists to exploit. Region spheres have an 18A radius
        # and the RBF edge features already span 20A, so the cap is tunable.
        dist2 = torch.clamp(dist2, min=self.epsilon, max=self.dist_clamp)

        if self.normalize:
            norm = (dist2.sqrt().detach() + self.epsilon)
            diff = diff / norm
            # Check for NaN/Inf in normalized diff
            diff = torch.where(torch.isfinite(diff), diff, torch.zeros_like(diff))
        return dist2, diff

    def _ff_block(self, x):
        """Feed Forward block.
        """
        x = self.drop_ff(self.act_ff(self.ff1(x)))
        return self.ff2(x)
    
    def forward(self, h, coord, edge_index, batch, edge_attr=None, node_attr=None):
        row, col = edge_index
        radial, coord_diff = self.coord2radial(edge_index, coord)

        # -- edge features --
        e_in = [h[row], h[col], radial]
        if edge_attr is not None: e_in.append(edge_attr)
        e = torch.cat(e_in, dim=-1)
        e = self.edge_mlp(e)
        if self.attention:
            att = self.att_mlp(e)
            e = e * att

        # -- coordinate update --
        coord_update = self.coord_mlp(e)  # [E,1]
        # Clamp coordinate updates to prevent explosion
        coord_update = torch.clamp(coord_update, -1.0, 1.0)
        trans = coord_diff * coord_update  # [E,3]
        
        # Check for NaN/Inf in coordinate updates
        trans = torch.where(torch.isfinite(trans), trans, torch.zeros_like(trans))
        
        agg_coord = scatter(trans, row, dim=0,
                            dim_size=coord.size(0),
                            reduce=self.coords_agg)
        coord = coord + agg_coord
        
        # Check for NaN/Inf in final coordinates
        coord = torch.where(torch.isfinite(coord), coord, torch.zeros_like(coord))
        
        if self.batch_norm and self.coord_norm:
            coord = self.norm_coord(coord, batch)

        # -- node update --
        agg_node = scatter(e, row, dim=0,
                           dim_size=h.size(0), reduce=self.node_agg)
        x_in = torch.cat([h, agg_node], dim=-1)
        if node_attr is not None:
            x_in = torch.cat([x_in, node_attr], dim=-1)
        h_new = self.node_mlp(x_in)
        if self.batch_norm:
            h_new = self.norm_node(h_new, batch)
        if self.residual and h_new.shape[-1] == h.shape[-1]:
            h_new = h + h_new

        # -- optional FFN --
        if self.ffn:
            if self.batch_norm:
                h_new = self.norm_ff1(h_new, batch)
            h_new = h_new + self._ff_block(h_new)
            if self.batch_norm:
                h_new = self.norm_ff2(h_new, batch)

        return h_new, coord, e

class EGNNLayer2(nn.Module):
    """
    EGNN layer with optional feed forward network and batch normalization.
    
    Args:
        input_nf: Number of input node features
        output_nf: Number of output node features
        hidden_nf: Number of hidden features
        edges_in_d: Number of input edge features
        act_fn: Activation function
        residual: Whether to use residual connections
        attention: Whether to use attention mechanism for edge features
        normalize: Whether to normalize coordinates
        coords_agg: Aggregation method for coordinates (mean, sum, max, min)
        tanh: Whether to use tanh activation for coordinate updates
        dropout: Dropout rate
        ffn: Whether to use feed forward network
        batch_norm: Whether to use batch normalization
    """
    def __init__(self, input_nf, output_nf, hidden_nf,
                 edges_in_d=0, act_fn=nn.SiLU(),
                 residual=True, attention=False, normalize=False,
                 coords_agg='mean', tanh=False, dropout=0.0, dist_clamp=100.0,
                 coord_norm=True, node_agg='sum',
                 ffn=False, batch_norm=True, dist_rbf=False, rbf_max=44.0,
                 rbf_count=16):
        super().__init__()
        self.input_nf = input_nf
        self.output_nf = output_nf
        self.hidden_nf = hidden_nf
        self.residual = residual
        self.attention = attention
        self.normalize = normalize
        self.coords_agg = coords_agg
        self.dist_clamp = dist_clamp
        # The coordinates here are a fixed crystallographic input, not a
        # quantity the model predicts, so normalising them is inherited from
        # EGNN settings where they are an output. Measured on the trained
        # model, InstanceNorm on the coordinates collapses squared distances
        # from a median of 281 to 5.4 after the first layer, which puts every
        # edge below `dist_clamp` and so disables the distance cap -- and with
        # it the geometric span -- in every layer but the first.
        self.coord_norm = coord_norm
        # Regions are complete graphs of 19 to 41 nodes, so a sum over
        # incident edges scales with region size by about 2.2x.
        self.node_agg = node_agg
        self.dist_rbf = dist_rbf
        self.rbf_count = rbf_count
        if dist_rbf:
            # Centres span the measured edge-length range rather than the 20A
            # of the cached static edge features, so nothing saturates at the
            # top end. sigma is the centre spacing, which makes neighbouring
            # basis functions cross near half height.
            self.register_buffer('rbf_mu',
                                 torch.linspace(0.0, rbf_max, rbf_count).view(1, -1))
            self.rbf_sigma = rbf_max / rbf_count
        self.tanh = tanh
        self.epsilon = 1e-8
        self.dropout = dropout
        self.ffn = ffn
        self.batch_norm = batch_norm

        # Edge MLP
        in_edge = input_nf*2 + (rbf_count if dist_rbf else 1) + edges_in_d
        self.edge_mlp = nn.Sequential(
            nn.Linear(in_edge, hidden_nf),
            act_fn, nn.Dropout(dropout),
            nn.Linear(hidden_nf, hidden_nf),
            act_fn, nn.Dropout(dropout),
        )
        if attention:
            self.att_mlp = nn.Sequential(nn.Linear(hidden_nf,1), nn.Sigmoid())

        # Coord MLP
        layer = nn.Linear(hidden_nf,1, bias=False)
        nn.init.xavier_uniform_(layer.weight, gain=0.001)
        coord_blocks = [nn.Linear(hidden_nf, hidden_nf), act_fn,
                        nn.Dropout(dropout), layer]
        if tanh: coord_blocks.append(nn.Tanh())
        self.coord_mlp = nn.Sequential(*coord_blocks)

        # Node MLP
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_nf + input_nf, hidden_nf),
            act_fn, nn.Dropout(dropout),
            nn.Linear(hidden_nf, output_nf),
        )

        # per-graph normalization
        if batch_norm:
            self.norm_node = InstanceNorm(output_nf, affine=True)
            self.norm_coord = InstanceNorm(3, affine=True)

        # FFN
        if ffn:
            self.ff1 = nn.Linear(output_nf, output_nf*2)
            self.ff2 = nn.Linear(output_nf*2, output_nf)
            self.act_ff = act_fn
            self.drop_ff = nn.Dropout(dropout)
            if batch_norm:
                self.norm_ff1 = InstanceNorm(output_nf, affine=True)
                self.norm_ff2 = InstanceNorm(output_nf, affine=True)

    def coord2radial(self, edge_index, coord):
        row, col = edge_index
        diff = coord[row] - coord[col]
        dist2 = (diff**2).sum(dim=-1, keepdim=True)

        if self.dist_rbf:
            # A single clamped scalar cannot represent this graph's geometry.
            # Measured over 341,820 edges of 400 regions: median length 16.5A,
            # p90 26.2A, longest 43.7A. dist_clamp=100 (10A) collapses 82.4% of
            # edges onto one value and dist_clamp=400 (20A) still collapses
            # 31.7%, so every pair beyond the cap looks identical to the layer.
            # An RBF basis over the full range separates them. It remains a
            # function of distance alone, so E(3) equivariance is untouched.
            dist = dist2.clamp(min=self.epsilon).sqrt()
            radial = torch.exp(-((dist - self.rbf_mu) / self.rbf_sigma) ** 2)
            if self.normalize:
                # Normalise by the true distance, not a clamped one: under
                # dist_clamp the direction vectors of all long edges were
                # scaled by the cap instead of their own length.
                diff = diff / (dist.detach() + self.epsilon)
                diff = torch.where(torch.isfinite(diff), diff, torch.zeros_like(diff))
            return radial, diff

        # Clamp distance to prevent extreme values
        # 100 means 10A. On this data 85% of edges are longer than that, so the
        # radial feature saturates across most of the graph and the layer loses
        # the geometry it exists to exploit. Region spheres have an 18A radius
        # and the RBF edge features already span 20A, so the cap is tunable.
        dist2 = torch.clamp(dist2, min=self.epsilon, max=self.dist_clamp)

        if self.normalize:
            norm = (dist2.sqrt().detach() + self.epsilon)
            diff = diff / norm
            # Check for NaN/Inf in normalized diff
            diff = torch.where(torch.isfinite(diff), diff, torch.zeros_like(diff))
        return dist2, diff

    def _ff_block(self, x):
        """Feed Forward block.
        """
        x = self.drop_ff(self.act_ff(self.ff1(x)))
        return self.ff2(x)
    
    def forward(self, h, coord, edge_index, batch, edge_attr=None, node_attr=None):
        row, col = edge_index
        radial, coord_diff = self.coord2radial(edge_index, coord)

        # -- edge features --
        e_in = [h[row], h[col], radial]
        if edge_attr is not None: e_in.append(edge_attr)
        e = torch.cat(e_in, dim=-1)
        e = self.edge_mlp(e)
        if self.attention:
            att = self.att_mlp(e)
            e = e * att

        # -- coordinate update --
        coord_update = self.coord_mlp(e)  # [E,1]
        # Clamp coordinate updates to prevent explosion
        coord_update = torch.clamp(coord_update, -1.0, 1.0)
        trans = coord_diff * coord_update  # [E,3]
        
        # Check for NaN/Inf in coordinate updates
        trans = torch.where(torch.isfinite(trans), trans, torch.zeros_like(trans))
        
        agg_coord = scatter(trans, row, dim=0,
                            dim_size=coord.size(0),
                            reduce=self.coords_agg)
        coord = coord + agg_coord
        
        # Check for NaN/Inf in final coordinates
        coord = torch.where(torch.isfinite(coord), coord, torch.zeros_like(coord))
        
        if self.batch_norm and self.coord_norm:
            coord = self.norm_coord(coord, batch)

        # -- node update --
        agg_node = scatter(e, row, dim=0,
                           dim_size=h.size(0), reduce=self.node_agg)
        x_in = torch.cat([h, agg_node], dim=-1)
        if node_attr is not None:
            x_in = torch.cat([x_in, node_attr], dim=-1)
        h_new = self.node_mlp(x_in)
        if self.batch_norm:
            h_new = self.norm_node(h_new, batch)
        if self.residual and h_new.shape[-1] == h.shape[-1]:
            h_new = h + h_new

        # -- optional FFN --
        if self.ffn:
            if self.batch_norm:
                h_new = self.norm_ff1(h_new, batch)
            h_new = h_new + self._ff_block(h_new)
            if self.batch_norm:
                h_new = self.norm_ff2(h_new, batch)

        return h_new, coord, e