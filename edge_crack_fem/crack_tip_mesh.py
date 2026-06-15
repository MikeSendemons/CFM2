"""
crack_tip_mesh.py
================================================================
Local mesh refinement around a crack tip using crack-tip
DEGENERATED 8-node isoparametric elements (Barsoum quarter-point
elements), in which local Nodes 1, 4 and 8 collapse onto the
crack tip and the two radial mid-side nodes are shifted to the
1/4-length position to reproduce the  r^(-1/2)  strain singularity.

Node convention (serendipity Q8):
    corners : 1,2,3,4  (CCW)         mid-sides : 5,6,7,8
    5 on edge 1-2 ,  6 on edge 2-3 ,  7 on edge 3-4 ,  8 on edge 4-1
Parent-element nodal (xi,eta):
    1(-1,-1) 2(1,-1) 3(1,1) 4(-1,1)
    5( 0,-1) 6(1, 0) 7(0,1) 8(-1,0)
================================================================
"""
import numpy as np


# ----------------------------------------------------------------------
# 1.  Q8 serendipity shape functions  (used for edge rendering + checks)
# ----------------------------------------------------------------------
_XI  = np.array([-1, 1, 1, -1, 0, 1, 0, -1], float)
_ETA = np.array([-1, -1, 1, 1, -1, 0, 1, 0], float)

def shape_Q8(xi, eta):
    """Return the 8 serendipity shape functions N1..N8 at (xi,eta)."""
    N = np.zeros(8)
    # corners
    for i in range(4):
        N[i] = 0.25 * (1 + _XI[i]*xi) * (1 + _ETA[i]*eta) \
                    * (_XI[i]*xi + _ETA[i]*eta - 1)
    # mid-sides
    N[4] = 0.5 * (1 - xi*xi) * (1 - eta)      # node 5
    N[5] = 0.5 * (1 + xi)    * (1 - eta*eta)  # node 6
    N[6] = 0.5 * (1 - xi*xi) * (1 + eta)      # node 7
    N[7] = 0.5 * (1 - xi)    * (1 - eta*eta)  # node 8
    return N


# ----------------------------------------------------------------------
# 2.  Mesh container
# ----------------------------------------------------------------------
class CrackTipMesh:
    """Holds nodes, elements and bookkeeping for the focused rosette."""
    def __init__(self):
        self.coords   = []        # list of (x,y)
        self.elements = []        # list of 8 global node ids (1..8 order)
        self.is_singular = []     # bool per element (first ring?)
        self._registry = {}       # canonical key -> global id
        self.tip_id   = None
        self.qp_nodes = set()     # ids that sit on a quarter point
        self.crack_face_nodes = {'upper': [], 'lower': []}

    # -- get-or-create a node from a canonical key ---------------------
    def _node(self, key, x, y, on_quarter=False):
        if key in self._registry:
            gid = self._registry[key]
        else:
            gid = len(self.coords)
            self.coords.append((x, y))
            self._registry[key] = gid
        if on_quarter:
            self.qp_nodes.add(gid)
        return gid


# ----------------------------------------------------------------------
# 3.  POINT LAYOUT  +  NODE ASSIGNMENT
# ----------------------------------------------------------------------
def generate_crack_tip_mesh(R=1.0, n_rings=4, n_sectors=8,
                            theta_start=-np.pi, theta_end=np.pi,
                            bias=1.6, quarter_point=True):
    """
    Build a focused 'spider-web' rosette of Q8 elements around a crack tip.

    Parameters
    ----------
    R           : outer radius of the refined region
    n_rings     : number of element rings from the tip outward
    n_sectors   : number of angular sectors (wedge elements per ring)
    theta_start : start angle (default -pi  -> lower crack face on -x axis)
    theta_end   : end   angle (default +pi  -> upper crack face on -x axis)
    bias        : >1 clusters rings towards the tip (refinement control)
    quarter_point : if True the first-ring radial mid-nodes move to r1/4
    """
    m = CrackTipMesh()

    # ---- (a) POINT LAYOUT SCHEME ------------------------------------
    # radial stations : r0 = 0 (tip), clustered towards the tip by 'bias'
    r = np.array([R * (k / n_rings) ** bias for k in range(n_rings + 1)])
    # angular stations
    th = np.linspace(theta_start, theta_end, n_sectors + 1)

    def xy(rad, ang):
        return rad * np.cos(ang), rad * np.sin(ang)

    # single shared tip node (ties collapsed corners -> pure r^(-1/2))
    m.tip_id = m._node(('TIP',), 0.0, 0.0)

    # ---- (b) NODE ASSIGNMENT  (build element by element) ------------
    for i in range(n_rings):              # ring index (inner radius = r[i])
        first_ring = (i == 0)
        for j in range(n_sectors):        # sector index (start angle th[j])
            ri, ro = r[i], r[i + 1]
            tj, tk = th[j], th[j + 1]
            tm = 0.5 * (tj + tk)          # mid angle

            # radial mid-radius: quarter point on the first ring
            if first_ring and quarter_point:
                rm = 0.25 * ro
            else:
                rm = 0.5 * (ri + ro)

            # ---- four corners -------------------------------------
            # inner corners collapse to the tip on the first ring
            if first_ring:
                n1 = n4 = m.tip_id
            else:
                n1 = m._node(('C', i, j),     *xy(ri, tj))
                n4 = m._node(('C', i, j + 1), *xy(ri, tk))
            n2 = m._node(('C', i + 1, j),     *xy(ro, tj))
            n3 = m._node(('C', i + 1, j + 1), *xy(ro, tk))

            # ---- four mid-sides -----------------------------------
            # node 5 : radial edge 1-2  (angle tj)   -> quarter point if first ring
            n5 = m._node(('R', i, j),     *xy(rm, tj), on_quarter=first_ring*quarter_point)
            # node 6 : outer arc 2-3     (radius ro)
            n6 = m._node(('A', i + 1, j), *xy(ro, tm))
            # node 7 : radial edge 3-4  (angle tk)   -> quarter point if first ring
            n7 = m._node(('R', i, j + 1), *xy(rm, tk), on_quarter=first_ring*quarter_point)
            # node 8 : inner arc 4-1     (radius ri) -> collapses to tip on first ring
            if first_ring:
                n8 = m.tip_id
            else:
                n8 = m._node(('A', i, j), *xy(ri, tm))

            m.elements.append([n1, n2, n3, n4, n5, n6, n7, n8])
            m.is_singular.append(first_ring)

    # ---- (c) tag the two crack-face node columns --------------------
    # lower face = angular line j=0 ; upper face = angular line j=n_sectors
    for i in range(1, n_rings + 1):
        m.crack_face_nodes['lower'].append(m._registry[('C', i, 0)])
        m.crack_face_nodes['upper'].append(m._registry[('C', i, n_sectors)])

    return m


# ----------------------------------------------------------------------
# 4.  quick self-report
# ----------------------------------------------------------------------
if __name__ == '__main__':
    mesh = generate_crack_tip_mesh()
    print(f"nodes            : {len(mesh.coords)}")
    print(f"elements         : {len(mesh.elements)}")
    print(f"singular elements: {sum(mesh.is_singular)}")
    print(f"quarter-pt nodes : {len(mesh.qp_nodes)}")
    print(f"tip node id      : {mesh.tip_id}  -> {mesh.coords[mesh.tip_id]}")
    print("first element (1..8):", mesh.elements[0])
