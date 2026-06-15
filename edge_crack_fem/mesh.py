# mesh.py — SENT plate mesh: geometrically graded conforming sunburst rosette
#
# Design (see plans/crack_tip_mesh_algorithm.md):
#
#   The whole plate is meshed as ONE sunburst of Q8 elements centred on the
#   crack tip.  Three radial zones:
#
#   zone 1 — singular core (ring 0):
#       degenerated quarter-point Q8 (local nodes 1=4=8 collapsed on the
#       tip, radial mid-nodes 5,7 at r1/4)  ->  exact r^(-1/2) singularity.
#
#   zone 2 — circular graded rings:
#       concentric CIRCULAR rings with geometric-progression radii
#       r_{k+1} = q * r_k  up to  r_cap = cap_frac * d_min,  where d_min is
#       the distance from the tip to the nearest plate edge.  Circular rings
#       are undistorted (constant-Jacobian-direction wedges), so the entire
#       refined region around the tip and along the crack faces is made of
#       well-shaped elements.  The geometric grading concentrates elements
#       intensively at the tip and, because two rays of the sunburst ARE the
#       crack faces, along the crack faces as well.
#
#   zone 3 — transition band:
#       n_transition outer layers that blend, ray by ray, from the last
#       circle (radius r_cap) to the rectangular plate boundary.  All mesh
#       distortion is confined to these few far-field layers, where the
#       solution is smooth and accuracy is insensitive to element shape.
#
#   Angular layout:
#       stations th_j in [-pi, +pi] measured from the crack-extension
#       direction.  A sine stretching with weight `face_bias` clusters the
#       stations toward th = +/-pi, i.e. toward the two crack faces.
#       Rays pointing exactly at the four plate corners are snapped/inserted
#       so every boundary sector lies on a single plate edge.
#       The rays th = -pi and th = +pi are geometrically coincident but
#       carry SEPARATE node columns -> the crack can open.
#
#   Crack rotation:
#       The crack pivots about its mouth M = (0, H/2) on the left plate
#       edge.  For inclination beta (radians, CCW from +x) the tip is
#       T = M + a*(cos beta, sin beta) and the whole sunburst is rotated
#       by beta.  The back-ray th = +/-pi always lands exactly on M, so the
#       mesh conforms to the boundary for any moderate beta.

import numpy as np


# Q8 serendipity shape functions (kept for edge rendering / checks)
_XI  = np.array([-1, 1, 1, -1, 0, 1, 0, -1], float)
_ETA = np.array([-1, -1, 1, 1, -1, 0, 1, 0], float)


def shape_Q8(xi, eta):
    N = np.zeros(8)
    for i in range(4):
        N[i] = 0.25 * (1 + _XI[i] * xi) * (1 + _ETA[i] * eta) * (
            _XI[i] * xi + _ETA[i] * eta - 1)
    N[4] = 0.5 * (1 - xi * xi) * (1 - eta)
    N[5] = 0.5 * (1 + xi) * (1 - eta * eta)
    N[6] = 0.5 * (1 - xi * xi) * (1 + eta)
    N[7] = 0.5 * (1 - xi) * (1 - eta * eta)
    return N


# ======================================================================
# 1.  Geometry helpers
# ======================================================================
def _ray_to_boundary(T, phi, W, H):
    """Distance from tip T (inside the plate) to the rectangle
    [0,W] x [0,H] along the ray with global angle `phi`."""
    c, s = np.cos(phi), np.sin(phi)
    t = np.inf
    if c > 1e-14:
        t = min(t, (W - T[0]) / c)
    if c < -1e-14:
        t = min(t, -T[0] / c)
    if s > 1e-14:
        t = min(t, (H - T[1]) / s)
    if s < -1e-14:
        t = min(t, -T[1] / s)
    return t


def _wrap_pi(x):
    """Wrap angle to (-pi, pi]."""
    y = (x + np.pi) % (2.0 * np.pi) - np.pi
    if y == -np.pi:
        y = np.pi
    return y


def _angular_stations(n_sectors, face_bias, corner_angles):
    """Local angular stations th_0=-pi < ... < th_n=+pi.

    A sine stretch clusters stations toward the crack faces (+/-pi):
        th(u) = pi * [ (1-b)*u + b*sin(pi*u/2) ],  u in [-1, 1]
    Corner directions are snapped onto the nearest interior station (or
    inserted) so each outer-boundary sector lies on one plate edge.
    """
    u = np.linspace(-1.0, 1.0, n_sectors + 1)
    b = float(np.clip(face_bias, 0.0, 0.95))
    th = np.pi * ((1.0 - b) * u + b * np.sin(0.5 * np.pi * u))
    th[0], th[-1] = -np.pi, np.pi

    th = list(th)
    for tc in corner_angles:
        k = int(np.argmin([abs(t - tc) for t in th]))
        gap = min(abs(th[max(k - 1, 0)] - tc), abs(th[min(k + 1, len(th) - 1)] - tc))
        if 0 < k < len(th) - 1 and abs(th[k] - tc) < 0.35 * gap:
            th[k] = tc                     # snap (avoids sliver sectors)
        else:
            th.append(tc)                  # insert a new corner ray
    return np.array(sorted(th))


# ======================================================================
# 2.  Mesh container
# ======================================================================
class SENTPlateMesh:
    """Holds nodes, elements, and bookkeeping for the sunburst mesh."""
    def __init__(self):
        self.coords = []          # list of (x, y)
        self.elements = []        # 8 node ids in local order 1..8
        self.is_singular = []     # bool per element (ring 0?)
        self.qp_nodes = set()     # ids at quarter-point positions
        self.tip_id = None
        self._reg = {}            # canonical key -> global id

    def _add(self, key, x, y, qp=False):
        if key not in self._reg:
            self._reg[key] = len(self.coords)
            self.coords.append((x, y))
        gid = self._reg[key]
        if qp:
            self.qp_nodes.add(gid)
        return gid


# ======================================================================
# 3.  Mesh generator
# ======================================================================
def generate_sent_mesh(W=0.1, a=0.03, H=None, beta=0.0, r1=None,
                       n_sectors=24, growth=1.35, n_transition=3,
                       face_bias=0.5, cap_frac=0.75):
    """Conforming Q8 sunburst mesh for the (possibly inclined) edge crack.

    Parameters
    ----------
    W : float — plate width [m]
    H : float or None — plate height [m]; default H = W (square plate)
    a : float — crack length [m]
    beta : float — crack inclination [rad], CCW from +x, pivoting about
           the crack mouth M = (0, H/2) on the left edge
    r1 : float or None — radius of the singular quarter-point ring.
         Default a/15 (small core -> intensive tip refinement)
    n_sectors : int — angular sectors over the full 2*pi sweep
    growth : float — geometric ratio of successive circular ring radii
             (~1.2 fine ... ~1.6 coarse); the realised ratio is reported
    n_transition : int — outer layers blending circle -> plate boundary
    face_bias : float in [0, 0.95] — angular clustering toward the crack
                faces (0 = uniform; larger -> thinner sectors at the faces)
    cap_frac : float — last circular ring at r_cap = cap_frac * d_min,
               d_min = distance from tip to the nearest plate edge

    Returns
    -------
    nodes : (n_nodes, 2) ndarray — global (x, y), plate = [0,W] x [0,H]
    elements : (n_elem, 8) ndarray — Q8 connectivity (local order 1..8)
    tip_id : int — global node id of the crack tip
    info : dict — bookkeeping incl. 'face_pairs' [(r, lower_id, upper_id)]
           for COD extrapolation and 'r_cap' for q-ring sizing
    """
    if H is None:
        H = W
    M = np.array([0.0, H / 2.0])                       # crack mouth (pivot)
    e1 = np.array([np.cos(beta), np.sin(beta)])        # crack direction
    T = M + a * e1                                     # crack tip
    if not (0 < T[0] < W and 0 < T[1] < H):
        raise ValueError(f"crack tip {T} outside the plate; reduce |beta|")

    d_min = min(T[0], W - T[0], T[1], H - T[1])
    r_cap = cap_frac * d_min
    if r1 is None:
        r1 = a / 15.0
    if not r1 < 0.5 * r_cap:
        raise ValueError(f"r1={r1:.4g} too large (r_cap={r_cap:.4g})")

    # ---- radial layers: r1, geometric progression up to r_cap ----------
    n_circ = max(1, int(np.ceil(np.log(r_cap / r1) / np.log(growth))))
    ratio = (r_cap / r1) ** (1.0 / n_circ)
    circ_radii = r1 * ratio ** np.arange(n_circ + 1)   # circ_radii[-1]=r_cap
    n_layers = (n_circ + 1) + n_transition             # element rings total

    # ---- angular stations (local, from crack-extension direction) ------
    corners = [(0.0, 0.0), (W, 0.0), (W, H), (0.0, H)]
    corner_angles = [_wrap_pi(np.arctan2(cy - T[1], cx - T[0]) - beta)
                     for cx, cy in corners]
    th = _angular_stations(n_sectors, face_bias, corner_angles)
    n_sect = len(th) - 1
    th_mid = 0.5 * (th[:-1] + th[1:])

    # boundary distance along every ray / mid-ray
    tB     = np.array([_ray_to_boundary(T, beta + t, W, H) for t in th])
    tB_mid = np.array([_ray_to_boundary(T, beta + t, W, H) for t in th_mid])

    # ---- radius of any node ---------------------------------------------
    def R_corner(L, j):
        """Radius of the corner node at layer L on ray j."""
        if L == 0:
            return 0.0
        if L <= n_circ + 1:
            return circ_radii[L - 1]
        g = (L - (n_circ + 1)) / float(n_transition)
        return r_cap + (tB[j] - r_cap) * g

    def R_arc(L, j):
        """Radius of the arc mid-node at layer L between rays j, j+1."""
        if L <= n_circ + 1:
            return circ_radii[L - 1]
        g = (L - (n_circ + 1)) / float(n_transition)
        return r_cap + (tB_mid[j] - r_cap) * g

    def P(rad, th_local):
        phi = beta + th_local
        return T + rad * np.array([np.cos(phi), np.sin(phi)])

    # ---- create nodes -----------------------------------------------------
    m = SENTPlateMesh()
    m.tip_id = m._add(('tip',), T[0], T[1])

    # ring-0 radial mid-nodes: quarter points on every ray
    for j in range(n_sect + 1):
        p = P(0.25 * circ_radii[0], th[j])
        m._add(('R', 0, j), p[0], p[1], qp=True)

    for L in range(1, n_layers + 1):
        for j in range(n_sect + 1):                    # corners on rays
            p = P(R_corner(L, j), th[j])
            m._add(('C', L, j), p[0], p[1])
        for j in range(n_sect):                        # arc mid-nodes
            p = P(R_arc(L, j), th_mid[j])
            m._add(('A', L, j), p[0], p[1])
        if L < n_layers:                               # radial mid-nodes
            for j in range(n_sect + 1):
                rm = 0.5 * (R_corner(L, j) + R_corner(L + 1, j))
                p = P(rm, th[j])
                m._add(('R', L, j), p[0], p[1])

    # ---- element connectivity --------------------------------------------
    def cid(L, j):
        return m.tip_id if L == 0 else m._reg[('C', L, j)]

    def aid(L, j):
        return m.tip_id if L == 0 else m._reg[('A', L, j)]

    def rid(L, j):
        return m._reg[('R', L, j)]

    for k in range(n_layers):
        for j in range(n_sect):
            m.elements.append([
                cid(k, j), cid(k + 1, j), cid(k + 1, j + 1), cid(k, j + 1),
                rid(k, j), aid(k + 1, j), rid(k, j + 1), aid(k, j),
            ])
            m.is_singular.append(k == 0)

    nodes = np.array(m.coords)
    elements = np.array(m.elements, dtype=int)

    # ---- crack-face node pairs (for COD extrapolation) --------------------
    # lower face = ray j=0 (th=-pi), upper face = ray j=n_sect (th=+pi)
    face_pairs = []                                    # (r, lower_id, upper_id)
    def _pair(key_lo, key_up):
        lo, up = m._reg[key_lo], m._reg[key_up]
        r = float(np.hypot(*(nodes[lo] - T)))
        face_pairs.append((r, lo, up))
    _pair(('R', 0, 0), ('R', 0, n_sect))               # quarter-point pair
    for L in range(1, n_layers + 1):
        _pair(('C', L, 0), ('C', L, n_sect))
        if L < n_layers:
            _pair(('R', L, 0), ('R', L, n_sect))
    face_pairs.sort(key=lambda p: p[0])

    info = {
        'mode': 'graded_sunburst',
        'n_nodes': len(nodes),
        'n_elem': len(elements),
        'n_singular': int(np.sum(m.is_singular)),
        'n_quarter_pt': len(m.qp_nodes),
        'r1': r1,
        'growth': ratio,
        'n_circ_rings': n_circ + 1,
        'n_transition': n_transition,
        'n_sectors': n_sect,
        'r_cap': r_cap,
        'beta': beta,
        'tip': T.copy(),
        'mouth': M.copy(),
        'face_pairs': face_pairs,
        'circ_radii': circ_radii,
    }
    return nodes, elements, m.tip_id, info


# ======================================================================
# 4.  Mesh-quality report
# ======================================================================
def mesh_quality(nodes, elements, tip_id=None):
    """Shape metrics from the 4 corner nodes of every element.

    Elements touching the tip are degenerate BY DESIGN (collapsed edge)
    and are excluded.  Returns dict with worst/mean aspect ratio and the
    worst corner angle [deg].
    """
    aspects, angles = [], []
    for conn in elements:
        if tip_id is not None and tip_id in conn:
            continue
        q = nodes[conn[:4]]
        d = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
        aspects.append(max(d) / max(min(d), 1e-300))
        for i in range(4):
            v1 = q[(i + 1) % 4] - q[i]
            v2 = q[(i - 1) % 4] - q[i]
            cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            angles.append(np.degrees(np.arccos(np.clip(cosang, -1, 1))))
    return {
        'aspect_max': float(np.max(aspects)),
        'aspect_mean': float(np.mean(aspects)),
        'angle_min_deg': float(np.min(angles)),
        'angle_max_deg': float(np.max(angles)),
    }


# ======================================================================
# 5.  Convenience wrapper  (backward-compatible interface)
# ======================================================================
def build_sent_mesh(W, a, y_crack=None, **kwargs):
    """Build SENT mesh.  Forwards to generate_sent_mesh."""
    return generate_sent_mesh(W=W, a=a, **kwargs)


# ======================================================================
# 6.  Quick self-report
# ======================================================================
if __name__ == '__main__':
    nodes, elements, tip_id, info = generate_sent_mesh()
    print({k: v for k, v in info.items()
           if k not in ('face_pairs', 'circ_radii', 'tip', 'mouth')})
    print('quality:', mesh_quality(nodes, elements, tip_id))
    print(f"tip node {tip_id} at ({nodes[tip_id, 0]:.4f}, {nodes[tip_id, 1]:.4f})")
