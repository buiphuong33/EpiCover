"""Per-residue surface-shape descriptors for EpiCover-G.

Why these features exist. Three things were measured on this dataset before this
module was written:

  * Removing the EGNN entirely does not cost AP -- it gains it, 0.3109 -> 0.3161.
    The geometric encoder is not extracting geometry that helps ranking.
  * A nonlinear per-residue head on ESM-C scores 0.2258 against logistic
    regression's 0.2233. Capacity is not the limit either.
  * ESM-C is a sequence-only model, so surface shape cannot be in its embedding
    except insofar as sequence predicts it.

So the gap is information, not capacity or message passing. These descriptors are
the information ESM-C cannot hold and the EGNN did not recover: how far a residue
sticks out, how convex its neighbourhood is, how buried it is. Protrusion and
planarity are long-standing epitope correlates, which is the point -- they are
cheap, interpretable, and orthogonal to a sequence PLM.

Everything is computed from backbone coordinates already on disk
(data/coords/<name>.npy, [L, 3, 3] = N, CA, C), so no new dependency and no
structure prediction. All descriptors are rotation- and translation-invariant.
"""
from typing import Optional

import numpy as np

# Neighbour-count shells, in Angstrom. The spread is deliberate: 6 A is contact
# scale, 16 A is the scale of a whole epitope patch, and the ratio between them
# is what distinguishes a protruding loop from a flat face.
SHELLS = (6.0, 8.0, 10.0, 12.0, 16.0)
CX_RADIUS = 10.0        # sphere for the protrusion index
CURV_RADIUS = 12.0      # neighbourhood for the local curvature fit
ATOM_VOLUME = 20.0      # A^3 per heavy atom, the usual CX convention

FEATURE_NAMES = (
    tuple(f'nbr_{r:g}' for r in SHELLS)
    + tuple(f'nbr_ratio_{r:g}' for r in SHELLS[1:])
    + ('cx', 'planarity', 'sphericity', 'elongation',
       'depth', 'depth_rel', 'outward_cos')
)
N_FEATURES = len(FEATURE_NAMES)


def _neighbour_counts(ca: np.ndarray, d: np.ndarray) -> np.ndarray:
    """How many residues fall inside each shell. Raw counts and shell ratios.

    The ratios matter more than the counts: a count scales with how big the
    protein is, while nbr_6 / nbr_16 is a local shape number that does not.
    """
    counts = np.stack([(d <= r).sum(axis=1).astype(np.float64) - 1.0
                       for r in SHELLS], axis=1)
    # nbr_6 / nbr_8, nbr_6 / nbr_10, ... : scale-free local shape
    ratios = counts[:, :1] / np.maximum(counts[:, 1:], 1.0)
    return counts, ratios


def _cx(coords: np.ndarray, ca: np.ndarray, d_atom: np.ndarray) -> np.ndarray:
    """Protrusion index: how much of a sphere around the residue is empty.

    CX = V_ext / V_int in the original definition. Here the occupied volume is
    estimated as (heavy atoms inside the sphere) * ATOM_VOLUME, which is the
    standard approximation, and the feature returned is the EXTERNAL fraction so
    that a protruding residue scores high.
    """
    v_sphere = 4.0 / 3.0 * np.pi * CX_RADIUS ** 3
    n_atoms = (d_atom <= CX_RADIUS).sum(axis=1).astype(np.float64)
    v_int = np.minimum(n_atoms * ATOM_VOLUME, v_sphere)
    return (v_sphere - v_int) / v_sphere


def _shape(ca: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Curvature of the local backbone, as the shape of its covariance.

    PCA on the CA positions within CURV_RADIUS gives eigenvalues l1 >= l2 >= l3.
    A flat face has l3 ~ 0 (planarity high); a protruding tip is elongated; a
    compact interior neighbourhood is spherical. Normalised by the trace so the
    numbers do not depend on how many neighbours there happen to be.
    """
    n = len(ca)
    out = np.zeros((n, 3))
    for i in range(n):
        pts = ca[d[i] <= CURV_RADIUS]
        if len(pts) < 4:
            out[i] = (0.0, 1.0, 0.0)
            continue
        c = pts - pts.mean(axis=0)
        ev = np.linalg.eigvalsh(c.T @ c / len(pts))[::-1]
        tot = ev.sum()
        if tot <= 0:
            out[i] = (0.0, 1.0, 0.0)
            continue
        l1, l2, l3 = ev / tot
        out[i] = (1.0 - l3 / max(l2, 1e-9),     # planarity
                  l3 / max(l1, 1e-9),           # sphericity
                  1.0 - l2 / max(l1, 1e-9))     # elongation
    return out


def _depth(ca: np.ndarray) -> np.ndarray:
    """Distance from the protein's centroid, raw and relative.

    A cheap stand-in for burial that needs no SASA: the relative form divides by
    the chain's own radius, so a residue on the rim of a small domain and one on
    the rim of a large one get the same number.
    """
    c = ca.mean(axis=0)
    r = np.linalg.norm(ca - c, axis=1)
    return np.stack([r, r / max(r.max(), 1e-9)], axis=1)


def _outward(ca: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Does the residue point away from its own neighbourhood?

    cos of the angle between (residue - centroid of chain) and
    (residue - centroid of its neighbours). Near 1 on a protruding tip, near 0
    on a flat patch, negative in a concave pocket. This is the one descriptor
    that separates a convex bump from a crater of the same neighbour count.
    """
    gc = ca.mean(axis=0)
    out = np.zeros(len(ca))
    for i in range(len(ca)):
        nb = ca[d[i] <= CURV_RADIUS]
        if len(nb) < 2:
            continue
        a = ca[i] - gc
        b = ca[i] - nb.mean(axis=0)
        na, nb_ = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-9 or nb_ < 1e-9:
            continue
        out[i] = float(a @ b / (na * nb_))
    return out


def surface_features(coords: np.ndarray) -> np.ndarray:
    """[L, 3, 3] backbone coordinates -> [L, N_FEATURES] descriptors."""
    coords = np.asarray(coords, dtype=np.float64)
    ca = coords[:, 1, :]
    flat = coords.reshape(-1, 3)
    flat = flat[np.isfinite(flat).all(axis=1)]

    d = np.linalg.norm(ca[:, None] - ca[None], axis=-1)
    d_atom = np.linalg.norm(ca[:, None] - flat[None], axis=-1)

    counts, ratios = _neighbour_counts(ca, d)
    feats = np.concatenate([
        counts,
        ratios,
        _cx(coords, ca, d_atom)[:, None],
        _shape(ca, d),
        _depth(ca),
        _outward(ca, d)[:, None],
    ], axis=1)
    assert feats.shape[1] == N_FEATURES, (feats.shape, N_FEATURES)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def standardise(feats: np.ndarray, stats: Optional[dict] = None):
    """Z-score with statistics taken from the training set only.

    The counts run to the hundreds while the ratios sit in [0, 1], so without
    this the count columns dominate every dot product in the first layer.
    """
    if stats is None:
        stats = {'mean': feats.mean(axis=0), 'std': feats.std(axis=0) + 1e-6}
    return (feats - stats['mean']) / stats['std'], stats
