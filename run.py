#!/usr/bin/env python
"""run.py — Edge-Crack FEM solver launcher.

Mesh: geometrically graded conforming "sunburst" rosette — a circular
core of degenerated quarter-point Q8 elements, geometric-progression
circular rings (intensive refinement at the tip and along the crack
faces), and a thin outer transition band to the rectangular boundary.

Usage:
    python run.py                              # single run, beta = 0
    python run.py --beta -20                   # inclined crack (deg)
    python run.py --sweep 0 45 5               # K(beta) study, 0..45 step 5
    python run.py --n-sectors 32 --r1 0.001    # mesh refinement controls
    python run.py --height-factor 3            # taller plate H = 3 W
    python run.py --help
"""

import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def parse_args():
    p = argparse.ArgumentParser(
        description='Edge-Crack FEM — graded sunburst mesh for the SENT specimen',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Mesh parameters:
  ring 0          circular ring of degenerated quarter-point Q8 elements
                  (nodes 1=4=8 collapsed on the tip), radius --r1
  circular zone   geometric-progression rings (ratio --growth) up to
                  ~0.75 x the tip-to-boundary distance; undistorted
  transition      --n-transition layers blending circle -> plate boundary
  --face-bias     clusters angular sectors toward the two crack faces

Crack rotation:
  --beta rotates the crack about its mouth (0, H/2) on the left edge,
  positive CCW, in degrees.  --sweep START STOP STEP runs a sequence of
  angles and writes K_vs_beta.csv / K_vs_beta.png.
""")
    p.add_argument('--beta', type=float, default=0.0,
                   help='crack inclination [deg] (default: %(default)s)')
    p.add_argument('--sweep', nargs=3, type=float, metavar=('START', 'STOP', 'STEP'),
                   default=None, help='sweep crack angle [deg]: start stop step')
    p.add_argument('--a', type=float, default=0.03,
                   help='crack length [m] (default: %(default)s)')
    p.add_argument('--width', type=float, default=0.1,
                   help='plate width W [m] (default: %(default)s)')
    p.add_argument('--height-factor', type=float, default=1.0,
                   help='plate height H = factor * W (default: %(default)s)')
    p.add_argument('--r1', type=float, default=None,
                   help='singular ring radius [m] (default: a/15)')
    p.add_argument('--n-sectors', type=int, default=24,
                   help='angular sectors (default: %(default)s)')
    p.add_argument('--growth', type=float, default=1.35,
                   help='radial geometric ratio (default: %(default)s)')
    p.add_argument('--n-transition', type=int, default=3,
                   help='transition layers to the boundary (default: %(default)s)')
    p.add_argument('--face-bias', type=float, default=0.5,
                   help='angular clustering toward crack faces, 0..0.95 '
                        '(default: %(default)s)')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    from edge_crack_fem.main import main as run_single, sweep_angles

    mesh_kw = dict(W=args.width, a=args.a,
                   H=args.height_factor * args.width,
                   r1=args.r1, n_sectors=args.n_sectors,
                   growth=args.growth, n_transition=args.n_transition,
                   face_bias=args.face_bias)

    if args.sweep is not None:
        import numpy as np
        b0, b1, db = args.sweep
        betas = np.arange(b0, b1 + 0.5 * db, db)
        sweep_angles(betas, **mesh_kw)
    else:
        run_single(beta_deg=args.beta, **mesh_kw)
