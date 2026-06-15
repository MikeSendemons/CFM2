"""
visualize.py  --  visual demonstrations for the crack-tip rosette mesh.
Produces three teaching figures:
  fig1_rosette.png        : the full focused mesh (curved Q8 edges)
  fig2_element.png        : one degenerate element, physical + parent space
  fig3_singularity.png    : strain ~ r^(-1/2) check (quarter-pt vs mid-pt)
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from crack_tip_mesh import generate_crack_tip_mesh, shape_Q8

plt.rcParams.update({'font.size': 11, 'figure.dpi': 130})

C_REG  = '#3b6ea5'   # regular element edge
C_SING = '#e0533d'   # singular element
C_FILL = '#fbe3df'   # singular fill
C_TIP  = '#c1121f'
C_QP   = '#f08a00'


# --- quadratic edge sampler (shows the quarter-point clustering) -------
def _edge(pa, pm, pb, n=14):
    s = np.linspace(-1, 1, n)
    L = 0.5 * s * (s - 1); M = 1 - s * s; Rr = 0.5 * s * (s + 1)
    return np.outer(L, pa) + np.outer(M, pm) + np.outer(Rr, pb)


def _element_curves(mesh, e):
    P = [np.array(mesh.coords[g]) for g in e]      # local nodes 1..8
    # edges: (1,5,2)(2,6,3)(3,7,4)(4,8,1)
    segs = []
    for a, mid, b in [(0, 4, 1), (1, 5, 2), (2, 6, 3), (3, 7, 0)]:
        segs.append(_edge(P[a], P[mid], P[b]))
    return segs


# ======================================================================
# FIGURE 1 : full rosette mesh
# ======================================================================
def fig_rosette(mesh, fname='fig1_rosette.png'):
    fig, ax = plt.subplots(figsize=(7.6, 7.2))

    # shade singular (first-ring) elements
    polys = []
    for e, sing in zip(mesh.elements, mesh.is_singular):
        if sing:
            pts = np.vstack(_element_curves(mesh, e))
            polys.append(pts)
    if polys:
        ax.add_collection(PolyCollection(polys, facecolors=C_FILL,
                                         edgecolors='none', zorder=0))

    # draw all element edges
    for e, sing in zip(mesh.elements, mesh.is_singular):
        col = C_SING if sing else C_REG
        lw  = 1.6 if sing else 1.0
        for seg in _element_curves(mesh, e):
            ax.plot(seg[:, 0], seg[:, 1], color=col, lw=lw, zorder=2)

    xs = [c[0] for c in mesh.coords]; ys = [c[1] for c in mesh.coords]
    # all nodes
    ax.scatter(xs, ys, s=9, color='#444', zorder=3)
    # quarter-point nodes
    qx = [mesh.coords[i][0] for i in mesh.qp_nodes]
    qy = [mesh.coords[i][1] for i in mesh.qp_nodes]
    ax.scatter(qx, qy, s=55, color=C_QP, edgecolor='k', lw=.6,
               zorder=5, label='1/4-point nodes')
    # tip
    tx, ty = mesh.coords[mesh.tip_id]
    ax.scatter([tx], [ty], s=150, color=C_TIP, edgecolor='k',
               zorder=6, label='crack tip (1=4=8)')

    # crack faces (negative x axis)
    rmax = max(np.hypot(x, y) for x, y in mesh.coords)
    ax.plot([-rmax, 0], [0, 0], color='k', lw=3, zorder=4)
    ax.annotate('crack', xy=(-0.72 * rmax, 0), xytext=(-0.72 * rmax, 0.12 * rmax),
                ha='center', fontsize=11)

    ax.set_aspect('equal'); ax.axis('off')
    ax.set_title('Focused rosette of crack-tip degenerated Q8 elements\n'
                 '(orange = quarter-point singular elements)', fontsize=12)
    ax.legend(loc='upper right', framealpha=.95)

    # ---- zoom inset on the singular core ----------------------------
    # first-ring radius = max radius among singular-element corners
    r1 = 0.0
    for e, s in zip(mesh.elements, mesh.is_singular):
        if s:
            r1 = max(r1, max(np.hypot(*mesh.coords[g]) for g in e))
    zin = ax.inset_axes([0.02, 0.02, 0.34, 0.34])
    polys = [np.vstack(_element_curves(mesh, e))
             for e, s in zip(mesh.elements, mesh.is_singular) if s]
    zin.add_collection(PolyCollection(polys, facecolors=C_FILL, edgecolors='none'))
    for e, s in zip(mesh.elements, mesh.is_singular):
        if s:
            for seg in _element_curves(mesh, e):
                zin.plot(seg[:, 0], seg[:, 1], color=C_SING, lw=1.6)
    zin.scatter(qx, qy, s=70, color=C_QP, edgecolor='k', lw=.6, zorder=5)
    zin.scatter([tx], [ty], s=140, color=C_TIP, edgecolor='k', zorder=6)
    zz = 1.25 * r1
    zin.set_xlim(-zz, zz); zin.set_ylim(-zz, zz)
    zin.set_aspect('equal'); zin.set_xticks([]); zin.set_yticks([])
    zin.set_title('zoom: singular core', fontsize=9)
    for sp in zin.spines.values():
        sp.set_edgecolor('gray')

    fig.tight_layout(); fig.savefig(fname, bbox_inches='tight'); plt.close(fig)
    return fname


# ======================================================================
# FIGURE 2 : one degenerate element  (physical | parent)
# ======================================================================
def fig_single_element(fname='fig2_element.png'):
    fig, (axp, axn) = plt.subplots(1, 2, figsize=(11, 5))

    # ----- physical-space degenerate element ------------------------
    l, h = 1.0, 0.6
    # local nodes 1..8 ; 1=4=8 at tip ; 5,7 at quarter points
    nd = {1: (0, 0), 2: (l, -h), 3: (l, h), 4: (0, 0),
          5: (l/4, -h/4), 6: (l, 0), 7: (l/4, h/4), 8: (0, 0)}
    P = {k: np.array(v) for k, v in nd.items()}
    for a, mid, b in [(1, 5, 2), (2, 6, 3), (3, 7, 4), (4, 8, 1)]:
        s = _edge(P[a], P[mid], P[b])
        axp.plot(s[:, 0], s[:, 1], color=C_SING, lw=2)
    # nodes + labels
    seen = {}
    for k in range(1, 9):
        x, y = P[k]
        key = (round(x, 6), round(y, 6))
        seen.setdefault(key, []).append(k)
    for (x, y), ks in seen.items():
        is_tip = (x == 0 and y == 0)
        is_qp  = any(kk in (5, 7) for kk in ks)
        c = C_TIP if is_tip else (C_QP if is_qp else '#444')
        sz = 170 if is_tip else (120 if is_qp else 70)
        axp.scatter([x], [y], s=sz, color=c, edgecolor='k', zorder=5)
        lbl = '=' .join(str(k) for k in ks)
        dx = -0.12 if x == 0 else 0.05
        axp.annotate(lbl, (x, y), xytext=(x + dx, y + 0.04),
                     fontsize=12, fontweight='bold')
    # quarter mark
    axp.annotate('', xy=(l/4, -h/4 - .12), xytext=(0, -.12),
                 arrowprops=dict(arrowstyle='<->', color='gray'))
    axp.text(l/8, -.20, 'l/4', ha='center', color='gray')
    axp.annotate('', xy=(l, -h/4 - .12), xytext=(l/4, -h/4 - .12),
                 arrowprops=dict(arrowstyle='<->', color='gray'))
    axp.text(0.6 * l, -.20, '3l/4', ha='center', color='gray')
    axp.set_title('Physical space  (Nodes 1, 4, 8 coincide at tip;\n'
                  'mid-nodes 5, 7 at the 1/4 point)')
    axp.set_aspect('equal'); axp.axis('off')

    # ----- parent (xi,eta) square -----------------------------------
    XI  = [-1, 1, 1, -1, 0, 1, 0, -1]
    ETA = [-1, -1, 1, 1, -1, 0, 1, 0]
    sq = [(-1,-1),(1,-1),(1,1),(-1,1),(-1,-1)]
    axn.plot([p[0] for p in sq], [p[1] for p in sq], color=C_REG, lw=2)
    for k in range(8):
        xi, eta = XI[k], ETA[k]
        is_tip = k in (0, 3, 7)
        is_qp  = k in (4, 6)
        c = C_TIP if is_tip else (C_QP if is_qp else '#444')
        axn.scatter([xi], [eta], s=120, color=c, edgecolor='k', zorder=5)
        axn.annotate(str(k+1), (xi, eta), xytext=(xi+0.06, eta+0.06),
                     fontsize=12, fontweight='bold')
    axn.annotate('', xy=(1.35, 0), xytext=(-1.35, 0),
                 arrowprops=dict(arrowstyle='->'))
    axn.annotate('', xy=(0, 1.35), xytext=(0, -1.35),
                 arrowprops=dict(arrowstyle='->'))
    axn.text(1.4, 0.06, r'$\xi$'); axn.text(0.06, 1.4, r'$\eta$')
    axn.text(-1.0, 1.18, 'edge 4-8-1 maps\nto the crack tip',
             color=C_TIP, fontsize=9)
    axn.set_title('Parent element  (regular Q8 in $\\xi,\\eta$)')
    axn.set_aspect('equal'); axn.axis('off')
    axn.set_xlim(-1.5, 1.6); axn.set_ylim(-1.5, 1.6)

    fig.tight_layout(); fig.savefig(fname, bbox_inches='tight'); plt.close(fig)
    return fname


# ======================================================================
# FIGURE 3 : numerical demonstration of  strain ~ r^(-1/2)
# ======================================================================
def fig_singularity(fname='fig3_singularity.png'):
    """
    Map xi -> x along the radial edge eta=-1 (edge 1-5-2) with the
    mid-node at l/4 (singular) vs l/2 (regular) and show de/dx ~ 1/sqrt(r).
    x(xi) = N1*x1 + N5*x5 + N2*x2  with x1=0, x2=l.
    """
    l = 1.0
    xi = np.linspace(-1, 1, 400)
    N1 = -0.5 * xi * (1 - xi)        # 1-D quadratic end node at xi=-1
    N5 = 1 - xi**2                   # mid node at xi=0
    N2 = 0.5 * xi * (1 + xi)         # end node at xi=+1

    fig, (axx, axe) = plt.subplots(1, 2, figsize=(11, 4.4))
    for xm, lab, col in [(l/4, 'quarter point  (singular)', C_SING),
                         (l/2, 'mid point  (regular)',      C_REG)]:
        x = N1*0 + N5*xm + N2*l
        # strain ~ d/dx of a field linear in xi : de/dx ∝ dxi/dx = 1/(dx/dxi)
        dx_dxi = np.gradient(x, xi)
        strain = 1.0 / dx_dxi
        r = np.clip(x, 1e-6, None)
        axx.plot(xi, x, color=col, lw=2, label=lab)
        axe.plot(r, strain, color=col, lw=2, label=lab)

    # reference 1/sqrt(r)  (exact asymptote of the quarter-point element)
    rr = np.linspace(1e-3, l, 200)
    axe.plot(rr, 1.0/np.sqrt(rr), 'k--', lw=1.2, label=r'exact $r^{-1/2}$')

    axx.set_xlabel(r'$\xi$'); axx.set_ylabel(r'$x = r$')
    axx.set_title('Iso-parametric mapping along the radial edge')
    axx.legend(); axx.grid(alpha=.3)
    axe.set_xlabel(r'$r = x$'); axe.set_ylabel(r'strain  $\sim d\xi/dx$')
    axe.set_title('Strain field along the radial edge')
    axe.set_ylim(0, 6); axe.legend(); axe.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(fname, bbox_inches='tight'); plt.close(fig)
    return fname


if __name__ == '__main__':
    mesh = generate_crack_tip_mesh(R=1.0, n_rings=4, n_sectors=8)
    print(fig_rosette(mesh))
    print(fig_single_element())
    print(fig_singularity())
