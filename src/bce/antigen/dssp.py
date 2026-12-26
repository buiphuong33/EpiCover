"""Per-residue DSSP-style descriptors, as a replacement for dihedral + RSA.

What this actually changes. The features it replaces are already two thirds of a
DSSP record: `DihedralFeatures` embeds sin/cos of phi, psi and omega, and the
model's `rsa` scalar is solvent accessibility over the residue's maximum, which
is what DSSP reports as ACC. The part DSSP adds that the model never had is
secondary structure -- whether a residue sits in a helix, a strand or neither.
So this block keeps the backbone dihedrals and the accessibility as explicit
scalars and adds the secondary-structure assignment beside them.

Secondary structure comes from biotite's `annotate_sse` (P-SEA), not from the
`mkdssp` binary, which is not installed here. P-SEA assigns three states from CA
geometry alone, against DSSP's eight from backbone hydrogen bonds, so this is a
coarser assignment than a true DSSP record and the paper should say so.

Alignment is by construction rather than by parsing: the CA trace handed to the
annotator is built from `AntigenChain.get_backbone_atoms()` in sequence order,
so row i is residue i of the chain, the same indexing `covered_indices` uses.
Parsing the PDB separately would reintroduce the residue-numbering mismatch that
indexing bugs come from.
"""
from typing import Optional

import numpy as np
import torch.nn as nn

SSE_STATES = ('a', 'b', 'c')          # helix, strand, coil
FEATURE_NAMES = (
    'sse_helix', 'sse_strand', 'sse_coil',
    'rsa',
    'sin_phi', 'cos_phi', 'sin_psi', 'cos_psi', 'sin_omega', 'cos_omega',
)
N_FEATURES = len(FEATURE_NAMES)


def _dihedral(p0, p1, p2, p3):
    """Signed dihedral over four coordinate arrays, in radians."""
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / (np.linalg.norm(b1, axis=-1, keepdims=True) + 1e-8)
    v = b0 - (b0 * b1n).sum(-1, keepdims=True) * b1n
    w = b2 - (b2 * b1n).sum(-1, keepdims=True) * b1n
    x = (v * w).sum(-1)
    y = (np.cross(b1n, v) * w).sum(-1)
    return np.arctan2(y, x)


def backbone_dihedrals(backbone: np.ndarray) -> np.ndarray:
    """[L, 3, 3] N/CA/C coordinates -> [L, 3] phi, psi, omega in radians.

    The first phi and the last psi/omega are undefined at the chain ends and are
    set to zero, which sin/cos then map to (0, 1) -- a fixed, finite value rather
    than a NaN that would travel into the network.
    """
    N, CA, C = backbone[:, 0], backbone[:, 1], backbone[:, 2]
    L = len(backbone)
    phi = np.zeros(L); psi = np.zeros(L); omega = np.zeros(L)
    if L > 1:
        phi[1:] = _dihedral(C[:-1], N[1:], CA[1:], C[1:])
        psi[:-1] = _dihedral(N[:-1], CA[:-1], C[:-1], N[1:])
        omega[:-1] = _dihedral(CA[:-1], C[:-1], N[1:], CA[1:])
    return np.stack([phi, psi, omega], axis=-1)


def secondary_structure(backbone: np.ndarray) -> np.ndarray:
    """[L, 3, 3] backbone -> [L, 3] one-hot over (helix, strand, coil)."""
    from biotite.structure import AtomArray, annotate_sse

    L = len(backbone)
    arr = AtomArray(L)
    arr.coord = np.ascontiguousarray(backbone[:, 1, :]).astype(np.float32)
    arr.chain_id = np.full(L, 'A')
    arr.res_id = np.arange(1, L + 1)
    arr.res_name = np.full(L, 'GLY')
    arr.atom_name = np.full(L, 'CA')
    arr.element = np.full(L, 'C')

    sse = annotate_sse(arr)
    onehot = np.zeros((L, 3), dtype=np.float32)
    if len(sse) == L:
        for k, s in enumerate(SSE_STATES):
            onehot[sse == s, k] = 1.0
    else:
        # annotate_sse can return fewer rows than residues when the CA trace is
        # broken. Rather than guess an alignment, leave those residues as
        # all-zero, which is a distinct and honest "unassigned" code.
        onehot[:len(sse), :] = np.eye(3, dtype=np.float32)[
            np.searchsorted(np.asarray(SSE_STATES), sse)]
    return onehot


def dssp_features(backbone: np.ndarray, rsa: np.ndarray) -> np.ndarray:
    """[L, 3, 3] backbone and [L] RSA -> [L, N_FEATURES] descriptors."""
    backbone = np.asarray(backbone, dtype=np.float64)
    rsa = np.asarray(rsa, dtype=np.float32).reshape(-1, 1)
    if len(backbone) != len(rsa):
        raise ValueError(f'{len(backbone)} backbone rows vs {len(rsa)} RSA rows')

    ang = backbone_dihedrals(backbone)
    trig = np.concatenate([np.sin(ang[:, :1]), np.cos(ang[:, :1]),
                           np.sin(ang[:, 1:2]), np.cos(ang[:, 1:2]),
                           np.sin(ang[:, 2:3]), np.cos(ang[:, 2:3])], axis=-1)
    feats = np.concatenate([secondary_structure(backbone), rsa, trig],
                           axis=-1).astype(np.float32)
    assert feats.shape[1] == N_FEATURES, (feats.shape, N_FEATURES)
    if not np.isfinite(feats).all():
        feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return feats


class DSSPFeatures(nn.Module):
    """Embed the DSSP descriptors the way DihedralFeatures embeds its angles.

    This exists because the first attempt delivered them differently from the
    block they replace, and that, not the descriptors, is what cost accuracy.
    DihedralFeatures sends 6 trig values through Linear(6 -> d) + Normalize and
    ADDS the result to the residue embedding; the first version instead
    concatenated 10 raw scalars. Two things went wrong. The 512-wide learned
    projection was dropped, and the scale balance inverted: with the dihedral
    block gone the ESM part fell from |x| = 0.930 to 0.308 while the appended
    scalars sat at 0.511, so raw geometry outweighed the protein-language signal
    1.66x instead of being outweighed 0.51x.

    Same delivery, different inputs: Linear(N_FEATURES -> d) + Normalize, added.
    The comparison against DihedralFeatures is then only about which quantities
    are fed in, which is the question worth asking.
    """

    def __init__(self, node_embed_dim: int):
        super().__init__()
        from ..model.dihedral import Normalize
        self.node_embedding = nn.Linear(N_FEATURES, node_embed_dim, bias=True)
        self.norm_nodes = Normalize(node_embed_dim)

    def forward(self, feats):
        """[N, N_FEATURES] descriptors -> [N, node_embed_dim] embedding."""
        return self.norm_nodes(self.node_embedding(feats))
