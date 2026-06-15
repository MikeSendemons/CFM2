# fracture.py — interaction integral & COD extrapolation for SIF
#
# Both extractors work in the CRACK-LOCAL frame (x1 along the crack
# extension direction, x2 normal to it), so an inclined crack
# (crack_angle != 0) is handled exactly: FE stresses, displacement
# gradients and the q-gradient are rotated into the local frame before
# the integrand is formed.
import numpy as np
from .element import jacobian_B
from .quadrature import gauss_2d


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _rot(crack_angle):
    """Rotation matrix Q: v_local = Q @ v_global (x1 = crack direction)."""
    c, s = np.cos(crack_angle), np.sin(crack_angle)
    return np.array([[c, s], [-s, c]])


def _stress_to_local(sig, c, s):
    """Voigt stress [sxx, syy, sxy] global -> crack-local frame."""
    sxx, syy, sxy = sig
    s11 = c * c * sxx + s * s * syy + 2.0 * c * s * sxy
    s22 = s * s * sxx + c * c * syy - 2.0 * c * s * sxy
    s12 = (c * c - s * s) * sxy + c * s * (syy - sxx)
    return np.array([s11, s22, s12])


def _fe_disp_grad(dN_xy, ue):
    """Full FE displacement gradient G[i,j] = du_i/dx_j (global frame)."""
    ux, uy = ue[0::2], ue[1::2]
    return np.array([[dN_xy[0] @ ux, dN_xy[1] @ ux],
                     [dN_xy[0] @ uy, dN_xy[1] @ uy]])


def _strain_from_stress(sig, C):
    """eps = C^-1 sig in Voigt notation. Returns (3,) = [e_xx, e_yy, e_xy]."""
    return np.linalg.solve(C, sig)


def _voigt_dot(sig, eps):
    """sig_ij eps_ij in Voigt notation (factor 2 for shear)."""
    return sig[0] * eps[0] + sig[1] * eps[1] + 2.0 * sig[2] * eps[2]


def _aux_disp_grad(r, theta, mu, kappa, mode='I'):
    """Analytic du_i^aux/dx1 for the Williams unit-K field (local frame).

    Chain rule: d/dx1 = cos(th) d/dr - sin(th)/r d/dth, with
        u = C0 sqrt(r) g(th),  C0 = 1/(2 mu sqrt(2 pi)).
    """
    if r < 1e-15:
        return np.zeros(2)
    C0 = 1.0 / (2.0 * mu * np.sqrt(2.0 * np.pi))
    ct, st = np.cos(theta), np.sin(theta)
    c2, s2 = np.cos(theta / 2.0), np.sin(theta / 2.0)

    if mode == 'I':
        gx = c2 * (kappa - ct)
        gxp = -0.5 * s2 * (kappa - ct) + c2 * st
        gy = s2 * (kappa - ct)
        gyp = 0.5 * c2 * (kappa - ct) + s2 * st
    else:  # mode II
        gx = s2 * (kappa + 2.0 + ct)
        gxp = 0.5 * c2 * (kappa + 2.0 + ct) - s2 * st
        gy = -c2 * (kappa - 2.0 + ct)
        gyp = 0.5 * s2 * (kappa - 2.0 + ct) + c2 * st

    inv_sqrt_r = 1.0 / np.sqrt(r)
    dux_dx1 = C0 * inv_sqrt_r * (0.5 * ct * gx - st * gxp)
    duy_dx1 = C0 * inv_sqrt_r * (0.5 * ct * gy - st * gyp)
    return np.array([dux_dx1, duy_dx1])


def build_q_ring(nodes, tip, r_in, r_out):
    """Nodal q-values for the interaction-integral domain.

    q = 1 inside r_in, 0 outside r_out, linear ramp between.
    """
    r = np.hypot(nodes[:, 0] - tip[0], nodes[:, 1] - tip[1])
    q = np.clip((r_out - r) / (r_out - r_in), 0.0, 1.0)
    q[r <= r_in] = 1.0
    return q


# ---------------------------------------------------------------------------
# Main fracture-mechanics functions
# ---------------------------------------------------------------------------

def auxiliary_fields(r, theta, mu, kappa, mode='I'):
    """Williams unit-K stress and displacement-gradient fields (local frame).

    Returns
    -------
    sig_aux : (3,) — stress in Voigt [s11, s22, s12]
    du_aux_dx1 : (2,) — [du1^aux/dx1, du2^aux/dx1]
    """
    if r < 1e-15:
        return np.zeros(3), np.zeros(2)
    sr = np.sqrt(1.0 / (2.0 * np.pi * r))
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    c3, s3 = np.cos(3.0 * theta / 2.0), np.sin(3.0 * theta / 2.0)
    if mode == 'I':
        sig = sr * np.array([c * (1.0 - s * s3),
                             c * (1.0 + s * s3),
                             c * s * c3])
    else:  # mode II
        sig = sr * np.array([-s * (2.0 + c * c3),
                             s * c * c3,
                             c * (1.0 - s * s3)])
    du_dx1 = _aux_disp_grad(r, theta, mu, kappa, mode)
    return sig, du_dx1


def interaction_integral(nodes, elements, u, C, Eprime, mu, kappa,
                         tip, q_nodal, crack_angle=0.0, mode='I', ngp=3):
    """I-integral (domain form) -> K_mode = (E'/2) * I.

        I = int_A [ sig_ij u^aux_i,1 + sig^aux_ij u_i,1
                    - W_int delta_1j ] q_,j dA          (crack-local frame)

    Written out per gradient direction (j = 1, 2):
        P1 = s11 a1 + s12 a2 + sa11 d1 + sa12 d2 - W_int
        P2 = s12 a1 + s22 a2 + sa12 d1 + sa22 d2
    with a = du^aux/dx1, d = du/dx1 (both 2-vectors in the local frame).

    Parameters
    ----------
    nodes, elements, u : standard FEM data
    C : (3,3) constitutive matrix (isotropic — frame invariant)
    Eprime : float — effective modulus
    mu, kappa : shear modulus / Kolosov constant
    tip : (2,) — crack-tip coordinates
    q_nodal : (n_nodes,) — nodal q-function values
    crack_angle : float — angle [rad] of the crack-extension direction
                  (local x1 axis) measured CCW from the global x axis
    mode : 'I' or 'II'
    ngp : Gauss quadrature order

    Returns
    -------
    K_mode : float — SIF for the chosen mode
    """
    Q = _rot(crack_angle)
    c, s = Q[0, 0], Q[0, 1]
    I_sum = 0.0
    for conn in elements:
        if np.all(q_nodal[conn] == 0):          # element outside the ring
            continue
        xy = nodes[conn]
        ue = u[np.ravel([(2 * i, 2 * i + 1) for i in conn])]
        qe = q_nodal[conn]
        for xi, eta, w in gauss_2d(ngp):
            B, detJ, N, dN_xy = jacobian_B(xi, eta, xy)
            # position relative to the tip, in the crack-local frame
            d_glob = np.array([N @ xy[:, 0] - tip[0], N @ xy[:, 1] - tip[1]])
            d_loc = Q @ d_glob
            r = np.hypot(d_loc[0], d_loc[1])
            theta = np.arctan2(d_loc[1], d_loc[0])
            # FE fields rotated into the local frame
            sig = _stress_to_local(C @ (B @ ue), c, s)       # (3,) Voigt
            G_loc = Q @ _fe_disp_grad(dN_xy, ue) @ Q.T
            d1, d2 = G_loc[0, 0], G_loc[1, 0]                # du_i/dx1
            dq = Q @ (dN_xy @ qe)                            # [q,1 ; q,2]
            # auxiliary fields (already local)
            sig_a, dua = auxiliary_fields(r, theta, mu, kappa, mode)
            a1, a2 = dua
            # interaction energy density (frame invariant)
            W_int = _voigt_dot(sig, _strain_from_stress(sig_a, C))
            # full integrand — includes the shear cross terms
            P1 = (sig[0] * a1 + sig[2] * a2
                  + sig_a[0] * d1 + sig_a[2] * d2 - W_int)
            P2 = (sig[2] * a1 + sig[1] * a2
                  + sig_a[2] * d1 + sig_a[1] * d2)
            I_sum += (P1 * dq[0] + P2 * dq[1]) * detJ * w
    return 0.5 * Eprime * I_sum


def K_by_cod_extrapolation(nodes, u, tip, mu, kappa, face_pairs,
                           crack_angle=0.0, r_fit_max=None):
    """Cross-check SIFs from crack-face relative displacements.

    Williams (unit K) on the faces gives
        du2(r) = u2_upper - u2_lower = K_I  (kappa+1)/mu sqrt(r/(2 pi))
        du1(r) = u1_upper - u1_lower = K_II (kappa+1)/mu sqrt(r/(2 pi))
    so K*(r) = mu/(kappa+1) sqrt(2 pi / r) du(r) is fitted linearly in r
    and extrapolated to r -> 0.

    Parameters
    ----------
    face_pairs : list of (r, lower_id, upper_id) — matched node pairs on
                 the two crack faces (mesh info['face_pairs'])
    crack_angle : float — crack direction [rad], as in interaction_integral
    r_fit_max : float or None — use only pairs with r <= r_fit_max
                (recommended: the radius of the circular mesh zone)

    Returns
    -------
    (K_I, K_II)
    """
    Q = _rot(crack_angle)
    r_vals, kI_star, kII_star = [], [], []
    for r, lo, up in face_pairs:
        if r < 1e-12 or (r_fit_max is not None and r > r_fit_max):
            continue
        du = Q @ (u[2 * up:2 * up + 2] - u[2 * lo:2 * lo + 2])
        fac = mu / (kappa + 1.0) * np.sqrt(2.0 * np.pi / r)
        r_vals.append(r)
        kII_star.append(fac * du[0])
        kI_star.append(fac * du[1])
    if len(r_vals) < 2:
        return 0.0, 0.0
    KI = np.polyfit(r_vals, kI_star, 1)[-1]      # intercept at r = 0
    KII = np.polyfit(r_vals, kII_star, 1)[-1]
    return KI, KII


def K_by_displacement_extrapolation(nodes, u, tip, kappa, mu, face_nodes):
    """Legacy single-face extrapolation (kept for compatibility).

    Assumes a horizontal crack and symmetric response: COD ~ 2|v|.
    Prefer K_by_cod_extrapolation with face pairs.
    """
    r_vals, K_star = [], []
    for nid in face_nodes:
        ri = np.hypot(*(nodes[nid] - tip))
        dv = 2.0 * abs(u[2 * nid + 1])
        if ri > 1e-9:
            r_vals.append(ri)
            K_star.append(mu / (kappa + 1.0) * np.sqrt(2.0 * np.pi / ri) * dv)
    if len(r_vals) < 2:
        return 0.0
    return np.polyfit(r_vals, K_star, 1)[-1]
