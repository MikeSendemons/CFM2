# postprocess.py — nodal stress recovery and field plotting
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from .element import jacobian_B, shape_q8, XI as _XI, ETA as _ETA
from .quadrature import gauss_2d

# Colormaps used throughout
_CMAP_DIV = 'RdBu_r'    # diverging — signed stress components
_CMAP_SEQ = 'inferno'   # sequential — always-positive fields (von Mises)


# Sub-triangulation of one Q8 element into 6 triangles using all 8 nodes
# (local order: corners 0-3, midsides 4=01, 5=12, 6=23, 7=30).
# This respects element boundaries AND the duplicated crack-face nodes,
# so the crack slit renders as a real discontinuity.
_Q8_TRIS = np.array([
    [0, 4, 7], [1, 5, 4], [2, 6, 5], [3, 7, 6],   # corner triangles
    [4, 5, 7], [5, 6, 7],                          # central quad 4-5-6-7
])


def q8_triangulation(nodes, elements):
    """Build a matplotlib Triangulation from Q8 connectivity.

    Each Q8 element is split into 6 triangles spanning all 8 of its nodes,
    so element edges (and the duplicated crack-face node columns) are
    honoured exactly — no triangle crosses the crack.
    """
    tris = np.vstack([conn[_Q8_TRIS] for conn in elements])
    return mtri.Triangulation(nodes[:, 0], nodes[:, 1], tris)


def recover_stresses(nodes, elements, u, C, ngp=3):
    """Recover nodal stresses by evaluating at each node's natural coordinates.

    For Q8, each of the 8 local nodes has a specific (xi, eta) in parent
    space.  Evaluating the stress polynomial there (rather than using a single
    element average) gives a stress field that is continuous inside every
    element and only needs averaging at shared inter-element boundaries.
    Degenerate tip-node positions (detJ ≈ 0) are skipped so the singular
    elements do not propagate infinite-stress artefacts to neighbouring nodes.

    Returns (n_nodes, 3) array: [σ_xx, σ_yy, σ_xy] per node.
    """
    # Natural coordinates of the 8 Q8 nodes (matches element.py XI/ETA)
    _node_xi  = np.array([-1,  1,  1, -1,  0,  1,  0, -1], float)
    _node_eta = np.array([-1, -1,  1,  1, -1,  0,  1,  0], float)

    n = len(nodes)
    s_sum = np.zeros((n, 3))
    count = np.zeros(n)
    for conn in elements:
        xy = nodes[conn]
        ue = u[np.ravel([(2 * i, 2 * i + 1) for i in conn])]
        for k_loc, gid in enumerate(conn):
            xi_k  = _node_xi[k_loc]
            eta_k = _node_eta[k_loc]
            try:
                B, detJ, *_ = jacobian_B(xi_k, eta_k, xy)
            except np.linalg.LinAlgError:
                continue                  # singular J at collapsed tip nodes
            if abs(detJ) < 1e-14:
                continue
            s_sum[gid] += C @ (B @ ue)
            count[gid] += 1
    # Nodes that received no contribution (only the tip) keep zero stress
    mask = count > 0
    result = np.zeros((n, 3))
    result[mask] = s_sum[mask] / count[mask, None]
    return result


def von_mises_stress(stress):
    """In-plane von Mises equivalent stress.

    Uses the 2-D formula (exact for plane stress; standard approximation for
    plane strain where σ_zz is ignored in the deviatoric norm):

        σ_vm = sqrt(σ_xx² − σ_xx·σ_yy + σ_yy² + 3 σ_xy²)

    Parameters
    ----------
    stress : (n_nodes, 3) array — [σ_xx, σ_yy, σ_xy] per node

    Returns
    -------
    (n_nodes,) array, always ≥ 0
    """
    s11, s22, s12 = stress[:, 0], stress[:, 1], stress[:, 2]
    return np.sqrt(np.maximum(0.0, s11**2 - s11*s22 + s22**2 + 3.0*s12**2))


def _contour_levels(value, n_fill, symmetric):
    """Robust percentile-clipped levels avoiding constant-field degeneration."""
    p2, p98 = np.nanpercentile(value, [2, 98])
    if symmetric:
        lim = max(abs(p2), abs(p98))
        lim = lim if lim > 1e-30 else 1.0
        vmin, vmax = -lim, lim
    else:
        vmin, vmax = p2, p98
        if vmax <= vmin:
            vmax = vmin + 1.0
    return np.linspace(vmin, vmax, n_fill + 1)


def plot_field(nodes, elements, value, title='sigma_yy',
               n_contours=14, cmap=None, symmetric=None,
               crack_line=None, tip_id=None):
    """Filled-contour + contour-line plot of a nodal scalar field.

    Contour lines (every other fill band) are drawn in black with inline
    labels, making the stress-distribution morphology easy to read.

    Parameters
    ----------
    nodes : (n_nodes, 2) array
    elements : (n_elem, 8) array
    value : (n_nodes,) array — scalar field to plot
    title : str — label used on colorbar and axes title
    n_contours : int — number of filled-contour bands (default 14)
    cmap : str or None — matplotlib colormap; auto-selected if None
    symmetric : bool or None — force diverging symmetry; auto-detected if None
    crack_line : ((x0,y0),(x1,y1)) or None — draws a dashed crack line
    tip_id : int or None — highlights the crack-tip node with a star

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    auto_sym = (value.min() < -1e-12 and value.max() > 1e-12)
    if symmetric is None:
        symmetric = auto_sym
    if cmap is None:
        cmap = _CMAP_DIV if symmetric else _CMAP_SEQ

    levels = _contour_levels(value, n_contours, symmetric)
    # subset of fill levels for the overlaid black lines (every 2nd band)
    line_levels = levels[1:-1:2]

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    tri = q8_triangulation(nodes, elements)

    tcf = ax.tricontourf(tri, value, levels=levels, cmap=cmap, extend='both')
    tc = ax.tricontour(tri, value, levels=line_levels,
                       colors='k', linewidths=0.45, alpha=0.65)
    ax.clabel(tc, inline=True, fontsize=6, fmt='%.2e', inline_spacing=4)

    cbar = fig.colorbar(tcf, ax=ax, shrink=0.92)
    cbar.set_label(title, fontsize=8)
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=9)
    ax.set_xlabel('x [m]', fontsize=8)
    ax.set_ylabel('y [m]', fontsize=8)

    if crack_line is not None:
        (x0, y0), (x1, y1) = crack_line
        ax.plot([x0, x1], [y0, y1], 'w--', lw=1.2, alpha=0.85, label='crack')
    if tip_id is not None:
        ax.plot(nodes[tip_id, 0], nodes[tip_id, 1], 'w*',
                markersize=9, markeredgecolor='k', markeredgewidth=0.6,
                zorder=5, label='tip')
    if crack_line is not None or tip_id is not None:
        ax.legend(fontsize=7, loc='upper right', framealpha=0.7)

    fig.tight_layout()
    return fig


def plot_stress_overview(nodes, elements, stress,
                          crack_line=None, tip_id=None,
                          n_contours=14, title=''):
    """2×2 panel overview: sigma_xx, sigma_yy, sigma_xy, von Mises stress.

    Each panel uses filled contours for smooth colour gradients, with
    overlaid black contour lines to show the stress-distribution morphology.
    Colour limits are clipped to the [2nd, 98th] percentile so the crack-tip
    singularity does not wash out the far-field colour range.

    Parameters
    ----------
    nodes : (n_nodes, 2) array
    elements : (n_elem, 8) array
    stress : (n_nodes, 3) array — [σ_xx, σ_yy, σ_xy] from recover_stresses
    crack_line : ((x0,y0),(x1,y1)) or None
    tip_id : int or None
    n_contours : int — filled-contour bands per panel (default 14)
    title : str — figure suptitle (empty → no suptitle)

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    vm = von_mises_stress(stress)
    panels = [
        (stress[:, 0], r'$\sigma_{xx}$ [Pa]',  _CMAP_DIV,  True),
        (stress[:, 1], r'$\sigma_{yy}$ [Pa]',  _CMAP_DIV,  True),
        (stress[:, 2], r'$\sigma_{xy}$ [Pa]',  _CMAP_DIV,  True),
        (vm,           r'von Mises [Pa]',        _CMAP_SEQ, False),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 9.5))
    tri = q8_triangulation(nodes, elements)

    for ax, (val, label, cmap, sym) in zip(axes.flat, panels):
        levels = _contour_levels(val, n_contours, sym)
        line_levels = levels[1:-1:2]

        tcf = ax.tricontourf(tri, val, levels=levels, cmap=cmap, extend='both')
        tc = ax.tricontour(tri, val, levels=line_levels,
                           colors='k', linewidths=0.4, alpha=0.55)
        # suppress inline labels in the overview — too crowded
        # ax.clabel(tc, ...)  (omitted intentionally)

        cbar = fig.colorbar(tcf, ax=ax, shrink=0.88)
        cbar.set_label(label, fontsize=8)
        # Show a few round-number ticks on the colorbar
        cbar.locator = plt.MaxNLocator(nbins=5)
        cbar.update_ticks()

        if crack_line is not None:
            (x0, y0), (x1, y1) = crack_line
            ax.plot([x0, x1], [y0, y1], 'w--', lw=1.2, alpha=0.85)
        if tip_id is not None:
            ax.plot(nodes[tip_id, 0], nodes[tip_id, 1], 'w*',
                    markersize=8, markeredgecolor='k', markeredgewidth=0.5,
                    zorder=5)

        ax.set_aspect('equal')
        ax.set_xlabel('x [m]', fontsize=8)
        ax.set_ylabel('y [m]', fontsize=8)
        ax.set_title(label, fontsize=9)
        ax.tick_params(labelsize=7)

    if title:
        fig.suptitle(title, fontsize=11, y=1.005)
    fig.tight_layout()
    return fig


def plot_mesh(nodes, elements, tip_id=None, a=None, y_crack=None,
              crack_line=None, highlight_tip_elements=True,
              title='Mesh (Q8)'):
    """Plot the Q8 finite element mesh with quadratic edge curves.

    Parameters
    ----------
    nodes : (n_nodes, 2) array
    elements : (n_elem, 8) array
    tip_id : int or None — crack-tip node id to highlight
    a : float or None — crack length (for drawing crack line)
    y_crack : float or None — crack y-coordinate
    highlight_tip_elements : bool — colour tip-adjacent elements differently
    title : str

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    # Edge connectivity for Q8: each edge is defined by 3 nodes
    # CCW: edge 0: (0,4,1), edge 1: (1,5,2), edge 2: (2,6,3), edge 3: (3,7,0)
    edges = [(0, 4, 1), (1, 5, 2), (2, 6, 3), (3, 7, 0)]

    # sampling points along a quadratic edge (in natural coordinate s ∈ [-1, 1])
    ns = 8  # sub-segments per edge
    s_vals = np.linspace(-1, 1, ns + 1)

    fig, ax = plt.subplots(figsize=(7, 7))

    # Identify tip-adjacent elements
    tip_elems = set()
    if tip_id is not None:
        for ei, conn in enumerate(elements):
            if tip_id in conn:
                tip_elems.add(ei)

    # Draw each element's edges
    for ei, conn in enumerate(elements):
        xy = nodes[conn]
        is_tip_elem = ei in tip_elems
        color = '#d62728' if (highlight_tip_elements and is_tip_elem) else '#1f77b4'
        lw = 1.2 if (highlight_tip_elements and is_tip_elem) else 0.5
        alpha = 0.9 if (highlight_tip_elements and is_tip_elem) else 0.5

        for c1, mid, c2 in edges:
            n1, nm, n2 = conn[c1], conn[mid], conn[c2]
            x_curve, y_curve = [], []
            for s in s_vals:
                # Quadratic 1D shape functions on s ∈ [-1, 1]:
                # N1 = 0.5*s*(s-1),  Nm = 1 - s²,  N2 = 0.5*s*(s+1)
                N1 = 0.5 * s * (s - 1.0)
                Nm = 1.0 - s**2
                N2 = 0.5 * s * (s + 1.0)
                x_curve.append(N1 * nodes[n1, 0] + Nm * nodes[nm, 0] + N2 * nodes[n2, 0])
                y_curve.append(N1 * nodes[n1, 1] + Nm * nodes[nm, 1] + N2 * nodes[n2, 1])
            ax.plot(x_curve, y_curve, color=color, linewidth=lw, alpha=alpha)

    # Draw crack line (either explicit endpoints or legacy horizontal form)
    if crack_line is not None:
        (x0, y0), (x1, y1) = crack_line
        ax.plot([x0, x1], [y0, y1], 'k--', linewidth=1.2, label='crack')
    elif a is not None and y_crack is not None:
        ax.plot([0, a], [y_crack, y_crack], 'k--', linewidth=1.0, label='crack')

    # Mark crack tip
    if tip_id is not None:
        ax.plot(nodes[tip_id, 0], nodes[tip_id, 1], 'r*',
                markersize=12, markeredgewidth=1.5, markeredgecolor='k',
                label='crack tip', zorder=5)

    ax.set_aspect('equal')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_title(title)
    ax.legend(loc='upper right', fontsize=7, framealpha=0.8)
    fig.tight_layout()
    return fig


# ======================================================================
# Displacement field recovery and visualisation
# ======================================================================

def recover_displacements(nodes, u):
    """Extract nodal displacement components from the global solution vector.

    The global vector *u* is stored in interleaved DOF order:
    [u_x0, u_y0, u_x1, u_y1, ...].

    Parameters
    ----------
    nodes : (n_nodes, 2) array
    u : (2*n_nodes,) array — global displacement solution

    Returns
    -------
    disp : (n_nodes, 3) array — columns are [u_x, u_y, |u|]
    """
    u_x = u[0::2]
    u_y = u[1::2]
    u_mag = np.sqrt(u_x**2 + u_y**2)
    return np.column_stack((u_x, u_y, u_mag))


def plot_displacement_overview(nodes, elements, u,
                                crack_line=None, tip_id=None,
                                n_contours=14, title=''):
    """1x3 panel overview: u_x, u_y, displacement magnitude |u|.

    Each panel uses filled contours with overlaid black contour lines,
    matching the visual style of ``plot_stress_overview``.  Colour limits
    are clipped to the [2nd, 98th] percentile to avoid the near-tip
    displacement gradient washing out the far-field colour range.

    Parameters
    ----------
    nodes : (n_nodes, 2) array
    elements : (n_elem, 8) array
    u : (2*n_nodes,) array — global displacement
    crack_line : ((x0,y0),(x1,y1)) or None
    tip_id : int or None
    n_contours : int — filled-contour bands per panel (default 14)
    title : str — figure suptitle (empty -> no suptitle)

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    disp = recover_displacements(nodes, u)
    panels = [
        (disp[:, 0], r'$u_x$ [m]',     _CMAP_DIV, True),
        (disp[:, 1], r'$u_y$ [m]',     _CMAP_DIV, True),
        (disp[:, 2], r'$|u|$ [m]',     _CMAP_SEQ, False),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    tri = q8_triangulation(nodes, elements)

    for ax, (val, label, cmap, sym) in zip(axes.flat, panels):
        levels = _contour_levels(val, n_contours, sym)
        line_levels = levels[1:-1:2]

        tcf = ax.tricontourf(tri, val, levels=levels, cmap=cmap, extend='both')
        tc = ax.tricontour(tri, val, levels=line_levels,
                           colors='k', linewidths=0.4, alpha=0.55)

        cbar = fig.colorbar(tcf, ax=ax, shrink=0.88)
        cbar.set_label(label, fontsize=8)
        cbar.locator = plt.MaxNLocator(nbins=5)
        cbar.update_ticks()

        if crack_line is not None:
            (x0, y0), (x1, y1) = crack_line
            ax.plot([x0, x1], [y0, y1], 'w--', lw=1.2, alpha=0.85)
        if tip_id is not None:
            ax.plot(nodes[tip_id, 0], nodes[tip_id, 1], 'w*',
                    markersize=8, markeredgecolor='k', markeredgewidth=0.5,
                    zorder=5)

        ax.set_aspect('equal')
        ax.set_xlabel('x [m]', fontsize=8)
        ax.set_ylabel('y [m]', fontsize=8)
        ax.set_title(label, fontsize=9)
        ax.tick_params(labelsize=7)

    if title:
        fig.suptitle(title, fontsize=11, y=1.02)
    fig.tight_layout()
    return fig
