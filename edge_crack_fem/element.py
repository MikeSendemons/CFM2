# element.py — Q8 shape functions, Jacobian, B-matrix, element stiffness
import numpy as np
from .quadrature import gauss_2d

# Natural coordinates of the 8 nodes (corners 1-4, mid-sides 5-8, CCW)
XI  = np.array([-1, 1, 1, -1,  0, 1, 0, -1], dtype=float)
ETA = np.array([-1, -1, 1,  1, -1, 0, 1,  0], dtype=float)


def shape_q8(xi, eta):
    """Return N (8,) and dN_dnat (2,8) = [dN/dxi; dN/deta]."""
    N = np.zeros(8)
    dxi = np.zeros(8)
    det = np.zeros(8)
    for i in range(8):
        xi_i, eta_i = XI[i], ETA[i]
        if xi_i != 0 and eta_i != 0:                       # corner
            N[i]   = 0.25 * (1 + xi * xi_i) * (1 + eta * eta_i) * (xi * xi_i + eta * eta_i - 1)
            dxi[i] = 0.25 * xi_i * (1 + eta * eta_i) * (2 * xi * xi_i + eta * eta_i)
            det[i] = 0.25 * eta_i * (1 + xi * xi_i) * (xi * xi_i + 2 * eta * eta_i)
        elif xi_i == 0:                                    # mid-side, eta=±1
            N[i]   = 0.5 * (1 - xi**2) * (1 + eta * eta_i)
            dxi[i] = -xi * (1 + eta * eta_i)
            det[i] = 0.5 * eta_i * (1 - xi**2)
        else:                                              # mid-side, xi=±1
            N[i]   = 0.5 * (1 + xi * xi_i) * (1 - eta**2)
            dxi[i] = 0.5 * xi_i * (1 - eta**2)
            det[i] = -eta * (1 + xi * xi_i)
    return N, np.vstack([dxi, det])


def jacobian_B(xi, eta, xy):
    """xy: (8,2) element node coords. Returns B (3,16), detJ, N (8,), dN_xy (2,8)."""
    N, dN_nat = shape_q8(xi, eta)            # dN_nat: (2,8)
    J = dN_nat @ xy                          # (2,2): rows d/dxi, d/deta
    detJ = np.linalg.det(J)
    dN_xy = np.linalg.solve(J, dN_nat)       # (2,8): rows d/dx, d/dy
    B = np.zeros((3, 16))
    B[0, 0::2] = dN_xy[0]                     # eps_xx = du/dx
    B[1, 1::2] = dN_xy[1]                     # eps_yy = dv/dy
    B[2, 0::2] = dN_xy[1]                     # gamma_xy
    B[2, 1::2] = dN_xy[0]
    return B, detJ, N, dN_xy


def element_stiffness(xy, C, t=1.0, ngp=3):
    """Q8 element stiffness via Gauss integration.  K^e = Σ Bᵀ C B t |J| w."""
    Ke = np.zeros((16, 16))
    for xi, eta, w in gauss_2d(ngp):
        B, detJ, *_ = jacobian_B(xi, eta, xy)
        Ke += (B.T @ C @ B) * t * detJ * w
    return Ke
