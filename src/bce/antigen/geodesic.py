"""Regions defined by distance along the molecular surface, not through it.

An 18 A sphere centred on a residue cuts straight through the protein. It picks
up buried residues an antibody never sees, and it joins the two walls of a cleft
that are close in space but on opposite faces, where a single CDR footprint
cannot reach both. A real epitope is a connected, fairly flat patch of surface
of roughly 700-900 A^2.

This replaces Euclidean distance with a geodesic approximation: distance along a
graph whose nodes are the surface residues and whose edges join surface residues
within `step` A of each other. A path therefore has to crawl over the surface,
cannot pass through the core, and cannot jump a cleft unless the rim actually
connects. No molecular-surface mesh and no new dependency: a MaSIF-style
treatment would build the solvent-excluded surface with MSMS and walk the mesh,
which is a project of its own, and this captures the part that matters for
deciding which residues belong together.

Two consequences to keep in mind when reading results:

  * geodesic distance is always >= Euclidean, so a geodesic radius of 18 gives
    SMALLER regions than an 18 A sphere. The Euclidean sweep found larger
    regions better (18 -> 20 -> 22), so the geodesic radius has to be swept
    rather than carried over.
  * buried residues are unreachable and so belong to no region. That is the
    intent, and it is harmless for scoring: labels already require RSA >= 0.25,
    so an excluded residue is a guaranteed negative, exactly as for the 51.7%
    of residues that no sphere covers today.
"""
from typing import Dict, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

STEP = 8.0          # A: two surface residues are adjacent within this distance
SURFACE_RSA = 0.25  # same threshold that defines region centres and labels


def surface_graph(ca: np.ndarray, surface: np.ndarray, step: float = STEP):
    """Sparse adjacency over surface residues, weighted by CA-CA distance."""
    idx = np.flatnonzero(surface)
    if len(idx) < 2:
        return idx, None
    d = np.linalg.norm(ca[idx][:, None] - ca[idx][None], axis=-1)
    adj = (d <= step) & (d > 0)
    w = np.where(adj, d, 0.0)
    return idx, csr_matrix(w)


def geodesic_coverage(ca: np.ndarray, rsa: np.ndarray, epitopes: np.ndarray,
                      radius: float, step: float = STEP,
                      surface_rsa: float = SURFACE_RSA,
                      min_size: int = 2) -> Dict[int, Tuple]:
    """coverage_dict in the same shape get_surface_coverage returns.

    Keys are centre residue indices; values are
    (covered_indices, covered_epitope_indices, precision, recall), so this is a
    drop-in replacement for the spherical version.
    """
    surface = np.asarray(rsa) >= surface_rsa
    idx, g = surface_graph(ca, surface, step)
    if g is None:
        return {}

    # all-pairs shortest path among surface residues; unreachable stays inf, so
    # a residue on a disconnected patch is correctly left out rather than being
    # pulled in by Euclidean proximity
    dist = dijkstra(g, directed=False)

    epi = np.asarray(epitopes).astype(bool)
    n_epi = int(epi.sum())
    out = {}
    for a, centre in enumerate(idx):
        within = dist[a] <= radius
        covered = idx[within]
        if len(covered) < min_size:
            continue
        cov_epi = covered[epi[covered]]
        precision = len(cov_epi) / len(covered)
        recall = len(cov_epi) / n_epi if n_epi else 0.0
        out[int(centre)] = (covered.tolist(), cov_epi.tolist(),
                            float(precision), float(recall))
    return out


def describe(ca: np.ndarray, rsa: np.ndarray, radius: float, step: float = STEP):
    """Region sizes and connectivity, for checking the graph is not shattered."""
    surface = np.asarray(rsa) >= SURFACE_RSA
    idx, g = surface_graph(ca, surface, step)
    if g is None:
        return dict(n_surface=int(surface.sum()), n_regions=0)
    dist = dijkstra(g, directed=False)
    reach = np.isfinite(dist).mean(axis=1)
    sizes = [(dist[a] <= radius).sum() for a in range(len(idx))]
    return dict(n_surface=int(surface.sum()),
                n_regions=int((np.asarray(sizes) >= 2).sum()),
                mean_size=float(np.mean(sizes)),
                median_size=float(np.median(sizes)),
                mean_reachable=float(reach.mean()))
