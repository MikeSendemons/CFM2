# solver.py — sparse linear solve
from scipy.sparse.linalg import spsolve


def solve(K, F):
    """Solve Ku = F for global displacement vector u.

    Parameters
    ----------
    K : scipy.sparse.csr_matrix (ndof, ndof)
    F : (ndof,) array

    Returns
    -------
    u : (ndof,) array — global displacement
    """
    return spsolve(K, F)
