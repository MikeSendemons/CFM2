# main.py — problem setup, orchestration, reporting
#
# Two entry points:
#   solve_sent(...)  — one analysis (arbitrary crack angle beta), returns dict
#   sweep_angles(...) — K_I, K_II versus crack inclination, plot + CSV
import numpy as np

from edge_crack_fem.mesh import generate_sent_mesh, mesh_quality
from edge_crack_fem.material import C_matrix, Eprime
from edge_crack_fem.assembly import assemble_K, top_traction, apply_fixed_bottom
from edge_crack_fem.solver import solve
from edge_crack_fem.postprocess import (recover_stresses, recover_displacements,
                                        plot_field, plot_mesh,
                                        plot_stress_overview,
                                        plot_displacement_overview,
                                        von_mises_stress)
from edge_crack_fem.fracture import (interaction_integral,
                                     K_by_cod_extrapolation,
                                     build_q_ring)


def reference_KI(sigma, a, W):
    """SENT handbook solution K_I = sigma sqrt(pi a) F(a/W).

    Valid for a long strip (H >> W) under remote tension with free end
    rotation.  For the square plate with a roller-supported bottom edge it
    is only an orientation value, and it applies to beta = 0 only.
    """
    aW = a / W
    F = (1.12 - 0.231 * aW + 10.55 * aW**2
         - 21.72 * aW**3 + 30.39 * aW**4)
    return sigma * np.sqrt(np.pi * a) * F


def solve_sent(W=0.1, a=0.03, H=None, beta_deg=0.0,
               E=200e9, nu=0.3, sigma=1e6, t=1.0, plane='stress',
               r1=None, n_sectors=24, growth=1.35, n_transition=3,
               face_bias=0.5, ngp=3,
               q_rings=((0.35, 0.85),), save_plots=True, tag='',
               verbose=True):
    """Run one SENT analysis and extract K_I, K_II.

    Parameters (selection)
    ----------------------
    beta_deg : crack inclination [deg], CCW about the crack mouth (0, H/2)
    q_rings  : tuple of (f_in, f_out) fractions of r_cap; the I-integral is
               evaluated on each ring (domain-independence check for free)
    save_plots : write mesh{tag}.png and sigma_yy{tag}.png

    Returns dict with KI, KII (first q-ring), KI_all/KII_all (every ring),
    KI_cod, KII_cod, Kref, mesh_info, quality, u, nodes, elements.
    """
    if H is None:
        H = W
    beta = np.radians(beta_deg)

    # ---- mesh -----------------------------------------------------------
    nodes, elements, tip_id, mi = generate_sent_mesh(
        W=W, a=a, H=H, beta=beta, r1=r1, n_sectors=n_sectors,
        growth=growth, n_transition=n_transition, face_bias=face_bias)
    qual = mesh_quality(nodes, elements, tip_id)
    if verbose:
        print(f"mesh: {mi['n_elem']} elements, {mi['n_nodes']} nodes "
              f"({mi['n_circ_rings']} circular rings + {mi['n_transition']} "
              f"transition, {mi['n_sectors']} sectors, r1={mi['r1']:.2e} m)")
        print(f"  quality (non-singular): aspect max {qual['aspect_max']:.2f}, "
              f"mean {qual['aspect_mean']:.2f}, "
              f"corner angles {qual['angle_min_deg']:.1f}-"
              f"{qual['angle_max_deg']:.1f} deg")

    # ---- assemble + solve -------------------------------------------------
    C = C_matrix(E, nu, plane)
    K = assemble_K(nodes, elements, C, t, ngp)
    F = top_traction(nodes, elements, H, sigma, t)
    K, F = apply_fixed_bottom(K, F, nodes)
    u = solve(K, F)

    # ---- SIF extraction ----------------------------------------------------
    mu = E / (2.0 * (1.0 + nu))
    kappa = (3.0 - nu) / (1.0 + nu) if plane == 'stress' else 3.0 - 4.0 * nu
    E_pr = Eprime(E, nu, plane)
    tip = mi['tip']
    r_cap = mi['r_cap']

    KI_all, KII_all = [], []
    for f_in, f_out in q_rings:
        q_nodal = build_q_ring(nodes, tip, f_in * r_cap, f_out * r_cap)
        KI_all.append(interaction_integral(
            nodes, elements, u, C, E_pr, mu, kappa, tip, q_nodal,
            crack_angle=beta, mode='I', ngp=ngp))
        KII_all.append(interaction_integral(
            nodes, elements, u, C, E_pr, mu, kappa, tip, q_nodal,
            crack_angle=beta, mode='II', ngp=ngp))

    KI_cod, KII_cod = K_by_cod_extrapolation(
        nodes, u, tip, mu, kappa, mi['face_pairs'],
        crack_angle=beta, r_fit_max=r_cap)

    # ---- plots ---------------------------------------------------------------
    if save_plots:
        import matplotlib.pyplot as plt
        crack_ln = (mi['mouth'], tip)
        panel_title = (f"SENT  a/W={a/W:.2f}  beta={beta_deg:g} deg  "
                       f"({mi['n_elem']} elements)")

        # mesh
        fig = plot_mesh(nodes, elements, tip_id=tip_id,
                        crack_line=crack_ln,
                        title=f"Q8 graded sunburst ({mi['n_elem']} elements, "
                              f"beta={beta_deg:g} deg)")
        fig.savefig(f'mesh{tag}.png', dpi=150, bbox_inches='tight')
        plt.close(fig)

        # recover stresses once; reuse for all plots
        stress = recover_stresses(nodes, elements, u, C)

        # 4-panel stress overview (sigma_xx, sigma_yy, sigma_xy, von Mises)
        fig = plot_stress_overview(nodes, elements, stress,
                                   crack_line=crack_ln,
                                   tip_id=tip_id,
                                   title=panel_title)
        fig.savefig(f'stress_overview{tag}.png', dpi=150, bbox_inches='tight')
        plt.close(fig)

        # individual sigma_yy panel (with contour labels — detail view)
        fig = plot_field(nodes, elements, stress[:, 1], r'$\sigma_{yy}$ [Pa]',
                         crack_line=crack_ln, tip_id=tip_id)
        fig.savefig(f'sigma_yy{tag}.png', dpi=150, bbox_inches='tight')
        plt.close(fig)

        # individual von Mises panel
        fig = plot_field(nodes, elements, von_mises_stress(stress),
                         r'von Mises [Pa]', symmetric=False,
                         crack_line=crack_ln, tip_id=tip_id)
        fig.savefig(f'von_mises{tag}.png', dpi=150, bbox_inches='tight')
        plt.close(fig)

        # ---- displacement overview (u_x, u_y, |u|) ------------------------
        fig = plot_displacement_overview(nodes, elements, u,
                                          crack_line=crack_ln,
                                          tip_id=tip_id,
                                          title=panel_title)
        fig.savefig(f'displacement_overview{tag}.png', dpi=150,
                    bbox_inches='tight')
        plt.close(fig)

    return {
        'KI': KI_all[0], 'KII': KII_all[0],
        'KI_all': KI_all, 'KII_all': KII_all,
        'KI_cod': KI_cod, 'KII_cod': KII_cod,
        'Kref': reference_KI(sigma, a, W),
        'mesh_info': mi, 'quality': qual,
        'nodes': nodes, 'elements': elements, 'tip_id': tip_id, 'u': u,
    }


def report_single(res, beta_deg=0.0):
    """Console report for one analysis (ASCII only — Windows consoles)."""
    KI, KII, Kref = res['KI'], res['KII'], res['Kref']
    print()
    print('=' * 60)
    print(f"  crack angle beta        = {beta_deg:g} deg")
    print(f"  K_I  (I-integral)       = {KI:.4e} Pa*sqrt(m)")
    print(f"  K_II (I-integral)       = {KII:.4e} Pa*sqrt(m)")
    print(f"  K_I  (COD extrapolation)= {res['KI_cod']:.4e} Pa*sqrt(m)")
    print(f"  K_II (COD extrapolation)= {res['KII_cod']:.4e} Pa*sqrt(m)")
    if len(res['KI_all']) > 1:
        spread = (max(res['KI_all']) - min(res['KI_all'])) / abs(KI) * 100
        print(f"  K_I domain spread       = {spread:.3f} %  "
              f"({len(res['KI_all'])} q-rings)")
    print(f"  K_I  (handbook, beta=0) = {Kref:.4e} Pa*sqrt(m)")
    print(f"  deviation vs handbook   = {100 * (KI - Kref) / Kref:+.2f} %")
    print('=' * 60)


def sweep_angles(betas_deg, csv_path='K_vs_beta.csv',
                 png_path='K_vs_beta.png', **kwargs):
    """Compute K_I(beta), K_II(beta) for a sequence of crack inclinations.

    The crack rotates about its mouth on the left plate edge.  Results are
    written to CSV and plotted (both normalised by sigma*sqrt(pi*a)).
    """
    kwargs.setdefault('verbose', False)
    sigma = kwargs.get('sigma', 1e6)
    a = kwargs.get('a', 0.03)
    K0 = sigma * np.sqrt(np.pi * a)

    rows = []
    for b in betas_deg:
        res = solve_sent(beta_deg=b, **kwargs)
        rows.append((b, res['KI'], res['KII'], res['KI_cod'], res['KII_cod']))
        print(f"  beta={b:+7.2f} deg   K_I={res['KI']:.4e}   "
              f"K_II={res['KII']:+.4e}   (COD: {res['KI_cod']:.3e}, "
              f"{res['KII_cod']:+.3e})")

    rows = np.array(rows)
    header = 'beta_deg,KI,KII,KI_cod,KII_cod'
    np.savetxt(csv_path, rows, delimiter=',', header=header, comments='')
    print(f"saved {csv_path}")

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(rows[:, 0], rows[:, 1] / K0, 'o-', label='$K_I$ (I-integral)')
    ax.plot(rows[:, 0], rows[:, 2] / K0, 's-', label='$K_{II}$ (I-integral)')
    ax.plot(rows[:, 0], rows[:, 3] / K0, '^--', alpha=0.6,
            label='$K_I$ (COD)')
    ax.plot(rows[:, 0], rows[:, 4] / K0, 'v--', alpha=0.6,
            label='$K_{II}$ (COD)')
    ax.set_xlabel(r'crack angle $\beta$ [deg]')
    ax.set_ylabel(r'$K / (\sigma\sqrt{\pi a})$')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"saved {png_path}")
    return rows


def main(**kwargs):
    """Single default analysis with plots and domain-independence check."""
    beta_deg = kwargs.pop('beta_deg', 0.0)
    kwargs.setdefault('q_rings', ((0.35, 0.85), (0.2, 0.6), (0.5, 0.95)))
    res = solve_sent(beta_deg=beta_deg, save_plots=True, **kwargs)
    report_single(res, beta_deg)
    return res


if __name__ == '__main__':
    main()
