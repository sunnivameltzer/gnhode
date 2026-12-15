"""
Geometry of a mass-spring system: WHERE the nodes rest and WHICH are connected.

Every generator returns a ``Geometry`` with the same three arrays, so everything
downstream (system params, IC sampler, displacement prior, observed-node rules,
notebooks) is written once against the triple and does not know whether the
graph is a regular lattice or a random one:

    rest_positions : (n_nodes, dim)  stress-free node positions
    connectivity   : (n_springs, 2)  [node_i, node_j] per spring (each once)
    rest_lengths   : (n_springs,)    natural length = |rest_i - rest_j|

Generators (selected by the ``geometry.type`` block of the data config):
    regular          nearest-neighbour lattice, shape [n_x, n_y(, n_z)], every rest
                     length = spacing (the original lattice experiment);
    poisson_delaunay n_nodes random points in a box with a minimum pairwise
                     distance (rejection sampling), connected by a Delaunay
                     triangulation (planar: no crossing edges) with the long
                     hull slivers pruned; rest lengths = the sampled edge lengths,
                     so the sampled placement is the stress-free state.

``surface_nodes`` (the "surface" observability rule) is the boundary of the
convex hull, which on a regular lattice is exactly the old boundary ring and on
a random graph the natural "outside" of the structure.
"""
from dataclasses import dataclass
import zlib

import numpy as np
import jax.numpy as jnp
import rootutils
from scipy.spatial import ConvexHull, Delaunay

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from experiments.mass_spring_lattice.vector_fields import (
    lattice_node_coords, build_lattice_connectivity, build_lattice_rest_lengths,
)


@dataclass(frozen=True)
class Geometry:
    rest_positions: np.ndarray      # (n_nodes, dim) float32
    connectivity:   np.ndarray      # (n_springs, 2) int32
    rest_lengths:   np.ndarray      # (n_springs,)  float32
    tag:            str             # short name for logs / bucket keys, e.g. "3x3", "pd9s0"
    shape:          tuple = None    # (n_x, n_y[, n_z]) for a regular lattice, else None

    @property
    def n_nodes(self) -> int:
        return int(self.rest_positions.shape[0])

    @property
    def dim(self) -> int:
        return int(self.rest_positions.shape[1])

    @property
    def n_springs(self) -> int:
        return int(self.connectivity.shape[0])


# ── Generators ─────────────────────────────────────────────────────────────────

def regular_lattice(shape, spacing: float) -> Geometry:
    """Nearest-neighbour lattice (the original experiment): node (ix, iy[, iz]) at
    spacing * (ix, iy[, iz]), flat index ix + n_x*(iy + n_y*iz), every rest length
    = spacing."""
    shape = tuple(int(s) for s in shape)
    rest = np.asarray(lattice_node_coords(shape), dtype=np.float32) * float(spacing)
    conn = np.asarray(build_lattice_connectivity(shape), dtype=np.int32)
    l0   = np.asarray(build_lattice_rest_lengths(shape, spacing=float(spacing)), dtype=np.float32)
    return Geometry(rest, conn, l0, tag="x".join(str(s) for s in shape), shape=shape)


def poisson_delaunay(n_nodes: int, box, min_dist: float, seed: int,
                     max_edge_factor: float = 1.6, max_degree: int = None,
                     max_tries: int = 100_000) -> Geometry:
    """
    Random irregular graph: n_nodes points in [0, box_0] x [0, box_1] (x ...) with
    every pairwise distance >= min_dist (rejection sampling), Delaunay-connected.

    Delaunay gives a planar nearest-neighbour graph (no crossing edges in 2D; the
    tetrahedralisation's edges in 3D). Two optional prunings, applied in order:
      max_edge_factor  edges longer than this times the median edge length are
                       dropped (the thin slivers along the convex hull, which
                       would be unphysically long springs);
      max_degree       keep an edge only if it is among the max_degree SHORTEST
                       edges of BOTH its endpoints (mutual nearest neighbours
                       within the triangulation), so every node has at most
                       max_degree springs. Needed in 3D, where the Delaunay
                       tetrahedralisation has ~15 edges per node against the
                       cubic lattice's <= 6; None = no cap (2D default).
    The graph is checked to stay connected after pruning. Rest lengths are the
    sampled edge lengths.

    Deterministic in ``seed``, so a bucket's graph is rebuilt identically from
    the saved config (training, transfer eval and the notebooks agree).
    """
    rng  = np.random.default_rng(int(seed))
    box  = np.asarray([float(b) for b in box], dtype=np.float64)
    dim  = box.shape[0]
    n    = int(n_nodes)
    pts  = []
    tries = 0
    while len(pts) < n:
        tries += 1
        if tries > max_tries:
            raise ValueError(
                f"poisson_delaunay: could not place {n} points with min_dist={min_dist} in a "
                f"box {box.tolist()} after {max_tries} tries; lower min_dist or n_nodes, or enlarge the box."
            )
        p = rng.uniform(0.0, 1.0, size=dim) * box
        if all(np.linalg.norm(p - q) >= float(min_dist) for q in pts):
            pts.append(p)
    rest = np.asarray(pts, dtype=np.float64)

    # Delaunay simplices -> unique undirected edges (i < j)
    tri = Delaunay(rest)
    edges = set()
    for simplex in tri.simplices:
        s = sorted(int(v) for v in simplex)
        for a in range(len(s)):
            for b in range(a + 1, len(s)):
                edges.add((s[a], s[b]))
    edges = np.asarray(sorted(edges), dtype=np.int32)
    lengths = np.linalg.norm(rest[edges[:, 1]] - rest[edges[:, 0]], axis=-1)

    # Prune the long hull slivers
    keep = lengths <= float(max_edge_factor) * np.median(lengths)
    edges, lengths = edges[keep], lengths[keep]

    # Degree cap: mutual k-nearest-neighbour filter within the (pruned) triangulation
    if max_degree is not None:
        k = int(max_degree)
        rank = {}                                   # (node, edge_index) -> rank of that edge at that node
        for node in range(n):
            idx = np.flatnonzero((edges[:, 0] == node) | (edges[:, 1] == node))
            for r, e in enumerate(idx[np.argsort(lengths[idx])]):
                rank[(node, int(e))] = r
        keep = np.array([rank[(int(i), e)] < k and rank[(int(j), e)] < k
                         for e, (i, j) in enumerate(edges)], dtype=bool)
        edges, lengths = edges[keep], lengths[keep]

    # Connectivity check (union-find)
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for i, j in edges:
        parent[find(int(i))] = find(int(j))
    if len({find(i) for i in range(n)}) != 1:
        raise ValueError(
            f"poisson_delaunay(seed={seed}): graph disconnected after pruning (max_edge_factor="
            f"{max_edge_factor}, max_degree={max_degree}); relax the pruning or change the seed."
        )
    return Geometry(rest.astype(np.float32), np.ascontiguousarray(edges), lengths.astype(np.float32),
                    tag=f"pd{n}s{int(seed)}", shape=None)


# ── Config -> geometry ─────────────────────────────────────────────────────────

def geometry_from_cfg(data_cfg, geometry=None) -> Geometry:
    """
    Build the geometry described by a config block.

    ``geometry`` is a geometry block (dict-like with a ``type`` key, as written in the
    yaml); None means ``data_cfg.geometry`` (the single-size path). The bucket path
    passes each entry of ``geometries_train`` / ``geometries_eval`` in turn.

    Compatibility: configs saved by runs before the geometry block existed carry
    only ``shape`` / ``spacing``; those are read as a regular lattice so old
    checkpoints still load in the notebooks. New configs should use ``geometry``.
    """
    if geometry is None:
        geometry = data_cfg.get("geometry", None)
    if geometry is None:
        if "shape" not in data_cfg:
            raise ValueError("data config has neither a `geometry` block nor the old `shape`/`spacing` keys.")
        return regular_lattice(list(data_cfg.shape), float(data_cfg.spacing))

    gtype = str(geometry.get("type", "regular")).lower()
    if gtype == "regular":
        return regular_lattice(list(geometry.shape), float(geometry.get("spacing", 1.0)))
    if gtype == "poisson_delaunay":
        max_degree = geometry.get("max_degree", None)
        return poisson_delaunay(
            n_nodes=int(geometry.n_nodes), box=list(geometry.box), min_dist=float(geometry.min_dist),
            seed=int(geometry.get("seed", 0)), max_edge_factor=float(geometry.get("max_edge_factor", 1.6)),
            max_degree=(None if max_degree is None else int(max_degree)),
        )
    raise ValueError(f"geometry.type='{gtype}' not understood: use 'regular' or 'poisson_delaunay'.")


# ── Observability helpers ──────────────────────────────────────────────────────

def surface_nodes(geom: Geometry, tol: float = 1e-6):
    """
    Flat indices of the nodes on the boundary of the convex hull of the rest
    positions (any node lying on a hull facet, not only the hull's vertices, so a
    regular lattice gives its whole boundary ring / all faces, as before).
    """
    rest = np.asarray(geom.rest_positions, dtype=np.float64)
    hull = ConvexHull(rest)
    # hull.equations: rows [normal..., offset] with normal.x + offset <= 0 inside
    dist = rest @ hull.equations[:, :-1].T + hull.equations[:, -1][None, :]   # (n_nodes, n_facets)
    on_boundary = np.any(np.abs(dist) <= tol * max(1.0, np.abs(rest).max()), axis=1)
    return [int(i) for i in np.flatnonzero(on_boundary)]


def interior_nodes_by_depth(geom: Geometry, select: str = "sorted", seed: int = 0):
    """
    Interior (non-surface) nodes, ordered so that the first k are the ones `hide_max: k`
    hides under the "surface" rule.
      select="sorted": from MOST interior (largest distance to the hull boundary) to least,
                       so hide_max hides the k most central nodes (adjacent for k > 1).
      select="random": a random permutation of the interior nodes, so hide_max hides k
                       interior nodes drawn uniformly at random. Deterministic: the
                       permutation depends only on `seed` and the geometry's tag, so the
                       same config gives the same hidden set at training and evaluation,
                       while different geometries get different selections.
    """
    surface = set(surface_nodes(geom))
    interior = [i for i in range(geom.n_nodes) if i not in surface]
    if select == "random":
        rng = np.random.default_rng([int(seed), zlib.crc32(str(geom.tag).encode())])
        return [int(i) for i in rng.permutation(interior)]
    if select != "sorted":
        raise ValueError(f"select='{select}' not understood: use \"sorted\" or \"random\".")
    rest = np.asarray(geom.rest_positions, dtype=np.float64)
    hull = ConvexHull(rest)
    dist = -(rest @ hull.equations[:, :-1].T + hull.equations[:, -1][None, :])  # >= 0 inside
    depth = dist.min(axis=1)                                                     # distance to nearest facet
    return sorted(interior, key=lambda i: -depth[i])
