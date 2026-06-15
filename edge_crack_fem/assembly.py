# assembly.py — global stiffness assembly, consistent nodal loads, Dirichlet BCs
import numpy as np
from scipy.sparse import lil_matrix, coo_matrix
from .element import element_stiffness


def element_dofs(conn):
    """Node ids -> interleaved DOF ids [2i, 2i+1, ...]."""
    d = np.empty(2 * len(conn), dtype=int)
    d[0::2] = 2 * np.asarray(conn)
    d[1::2] = 2 * np.asarray(conn) + 1
    return d


def assemble_K(nodes, elements, C, t=1.0, ngp=3):
    """Assemble global sparse stiffness matrix K.

    Uses COO-format accumulation so that duplicate DOF indices (which arise
    in collapsed/degenerated crack-tip elements) are correctly summed rather
    than overwritten.  numpy's fancy-index scatter  K[ix_(d,d)] += Ke  has
    a known last-write-wins bug for repeated indices and must NOT be used.

    Parameters
    ----------
    nodes : (n_nodes, 2) array
    elements : (n_elem, 8) array
    C : (3, 3) array — constitutive matrix
    t : float — thickness
    ngp : int — Gauss quadrature order

    Returns
    -------
    K : scipy.sparse.csr_matrix (2*n_nodes, 2*n_nodes)
    """
    ndof   = 2 * len(nodes)
    ndof_e = 16                           # 8 nodes × 2 DOFs per element
    n_elem = len(elements)

    i_idx = np.empty(n_elem * ndof_e * ndof_e, dtype=int)
    j_idx = np.empty(n_elem * ndof_e * ndof_e, dtype=int)
    data  = np.empty(n_elem * ndof_e * ndof_e)

    for e, conn in enumerate(elements):
        xy   = nodes[conn]
        Ke   = element_stiffness(xy, C, t, ngp)
        dofs = element_dofs(conn)          # (16,) — may contain duplicates
        sl   = slice(e * ndof_e * ndof_e, (e + 1) * ndof_e * ndof_e)
        i_idx[sl] = np.repeat(dofs, ndof_e)
        j_idx[sl] = np.tile(dofs, ndof_e)
        data[sl]  = Ke.ravel()

    # coo_matrix.tocsr() sums duplicate (i,j) entries — correct scatter-add
    return coo_matrix((data, (i_idx, j_idx)), shape=(ndof, ndof)).tocsr()


def top_traction(nodes, elements, W, sigma, t=1.0, tol=1e-9):
    """Consistent nodal load vector from uniform traction σ on top edge y = W.

    Uses 3-point 1D Gauss quadrature along the quadratic edge trace.
    """
    F = np.zeros(2 * len(nodes))
    gp1d = [(-0.7745966692, 0.5555555556),
            (0.0, 0.8888888889),
            (0.7745966692, 0.5555555556)]
    for conn in elements:
        # find an element edge whose 3 nodes lie on y = W (top)
        for (c1, mid, c2) in [(0, 4, 1), (1, 5, 2), (2, 6, 3), (3, 7, 0)]:
            ids = [conn[c1], conn[mid], conn[c2]]
            if np.all(np.abs(nodes[ids, 1] - W) < tol):
                xs = nodes[ids, 0]
                for s, wq in gp1d:
                    N = np.array([0.5 * s * (s - 1), 1 - s**2, 0.5 * s * (s + 1)])  # quad 1D
                    dxds = np.array([s - 0.5, -2 * s, s + 0.5]) @ xs
                    Jl = abs(dxds)
                    fy = N * sigma * t * Jl * wq           # traction in +y
                    for k, nid in enumerate(ids):
                        F[2 * nid + 1] += fy[k]
    return F


def apply_fixed_bottom(K, F, nodes, tol=1e-9, penalty=None):
    """Roller support on the bottom edge (y ≈ 0) plus one anchor.

    All bottom nodes: v = 0  (prevents rigid-body vertical translation).
    One bottom node at mid-width: u = 0  (prevents rigid-body horizontal
    translation without suppressing the natural Poisson contraction of the
    rest of the bottom edge).

    Clamping the entire bottom (u = v = 0 everywhere) is wrong for SENT:
    it prevents lateral contraction, introduces artificial bending, and
    contaminates the global stress field with spurious sigma_xx.
    """
    if penalty is None:
        # scale with the stiffness diagonal: a fixed 1e12 is barely above
        # K's own entries (~E*t) and gives visibly compliant supports
        penalty = 1e8 * K.diagonal().max()
    bottom = np.where(np.abs(nodes[:, 1]) < tol)[0]         # y ≈ 0
    # pick the single bottom node closest to mid-width as the horizontal anchor
    mid_x = 0.5 * (nodes[bottom, 0].min() + nodes[bottom, 0].max())
    anchor = bottom[np.argmin(np.abs(nodes[bottom, 0] - mid_x))]

    K = K.tolil()
    for nid in bottom:
        d_v = 2 * nid + 1                                   # v-DOF only
        K[d_v, d_v] += penalty
        F[d_v] = 0.0
    # one extra u-DOF constraint at the anchor to prevent rigid horizontal shift
    d_u = 2 * anchor
    K[d_u, d_u] += penalty
    F[d_u] = 0.0
    return K.tocsr(), F
