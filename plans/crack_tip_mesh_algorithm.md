# Crack-Tip Meshing: the Geometrically Graded Sunburst
### Degenerated Quarter-Point Q8 Core + Graded Circular Rings + Boundary Transition

*Computational Fracture Mechanics — meshing algorithm for `edge_crack_fem/mesh.py`*

---

## 1. Objective and design history

We need a Q8 mesh of the SENT plate that

1. reproduces the $r^{-1/2}$ crack-tip singularity exactly (quarter-point core);
2. refines **intensively around the crack tip and along the two crack faces**,
   where the field gradients live;
3. contains **no slender, distorted elements** anywhere near the tip — element
   distortion is pushed entirely into a thin far-field band;
4. conforms exactly to the rectangular plate boundary; and
5. supports **rotating the crack by an angle β about its mouth** (the point
   where the crack meets the cracked plate edge), so that $K_I(\beta)$,
   $K_{II}(\beta)$ studies need no special-case meshing.

Two earlier schemes were retired:

| Scheme | Why it was retired |
|---|---|
| Structured grid + node doubling + quarter-point shift | Uniform resolution: tip starved, far field wasteful; no face refinement. |
| "Morphed rosette" (every ring interpolates circle → rectangle) | The morph distorts **all** rings, including the ones at the tip; power-law radii produced slender high-aspect elements; accuracy suffered badly. |

The production algorithm keeps the single-sunburst topology (it is what makes
crack rotation trivial) but separates *refinement* from *boundary fitting*.

---

## 2. The degenerated quarter-point element (unchanged theory)

Serendipity Q8 numbering: corners 1–4 (CCW), mid-sides 5 (edge 1–2),
6 (2–3), 7 (3–4), 8 (4–1); parent coordinates
1(−1,−1) 2(1,−1) 3(1,1) 4(−1,1) 5(0,−1) 6(1,0) 7(0,1) 8(−1,0).

**Degeneration.** The parent edge ξ = −1 (nodes 4–8–1) is collapsed onto the
tip by assigning **one shared global node** to local nodes 1, 4 and 8:

$$\boxed{\;\text{Node }1=\text{Node }4=\text{Node }8=\text{crack tip}\;}$$

Sharing a single node removes the spurious $r^{-1}$ term and keeps the strain
energy bounded.

**Quarter point.** The mid-nodes of the two radial edges (5 and 7) move from
$l/2$ to $l/4$ from the tip. On edge 1–5–2 with $x_1=0,\,x_5=l/4,\,x_2=l$:

$$x=\frac{l}{4}(1+\xi)^2 \;\Longrightarrow\; \xi=2\sqrt{x/l}-1,\qquad
\varepsilon \sim \frac{\partial \xi}{\partial x}=\frac{1}{\sqrt{l\,x}}\propto r^{-1/2}.$$

Because every radial line of the collapsed triangle is a line of constant η,
the singularity holds along **all** rays — the key advantage over the
non-degenerated rectangular quarter-point element. Ordinary 3×3 Gauss
integration is used; no special quadrature is needed.

![Single degenerate quarter-point element](../ref_figure/fig2_element.png)
![Quarter-point map and strain singularity](../ref_figure/fig3_singularity.png)

---

## 3. Geometry: crack rotation about the mouth

Plate $[0,W]\times[0,H]$ (default $H=W$). The crack **mouth** is fixed at
$M=(0,\,H/2)$ on the left edge and acts as the pivot:

$$\mathbf e_1=(\cos\beta,\ \sin\beta),\qquad T = M + a\,\mathbf e_1 .$$

All angles below are **local** angles θ measured from $\mathbf e_1$ (the
crack-extension direction); a ray with local angle θ has global direction
$\beta+\theta$. The two crack faces are the rays $\theta=\pm\pi$; the back-ray
passes through $M$ by construction, so the crack always terminates exactly on
the boundary, for any β that keeps the tip inside the plate.

`_ray_to_boundary(T, φ, W, H)` returns the distance $t_B(\varphi)$ from the
tip to the rectangle along a ray — the only geometric primitive needed.

---

## 4. Radial layout: three zones

Let $d_{\min}$ = distance from the tip to the nearest plate edge and
$r_{\text{cap}} = c_f\, d_{\min}$ (default $c_f = 0.75$).

| Zone | Radii | Shape | Purpose |
|---|---|---|---|
| **0 — singular core** | $[0,\ r_1]$, default $r_1=a/15$ | collapsed QP triangles | exact $r^{-1/2}$ |
| **1 — circular graded** | $r_{k+1}=q\,r_k$ up to $r_\text{cap}$ | perfect circular wedges | intensive, undistorted refinement at tip **and along the faces** |
| **2 — transition band** | $n_t$ layers (default 3) | per-ray blend circle → boundary | confine all distortion to the smooth far field |

**Geometric grading.** Given a target ratio `growth` $q_0$ (default 1.35),

$$n_\text{circ}=\Big\lceil \frac{\ln(r_\text{cap}/r_1)}{\ln q_0}\Big\rceil,
\qquad q=(r_\text{cap}/r_1)^{1/n_\text{circ}},$$

so the last circle lands **exactly** on $r_\text{cap}$. Geometric radii match
the self-similar $r^{-1/2}$ field: each ring carries a roughly equal share of
the discretisation error, and the radial thickness $\Delta r_k=(q-1)r_k$ stays
proportional to the local arc length $r_k\,\Delta\theta$ — i.e. **aspect ratio
is constant by construction** in the whole circular zone.

**Transition.** For layer $\ell=1..n_t$ and ray $j$, the corner radius is

$$R_j(\ell)=r_\text{cap}+\big(t_B(\varphi_j)-r_\text{cap}\big)\frac{\ell}{n_t}.$$

Since the boundary point of a ray lies *on that same ray*, the transition
moves nodes only radially — the sunburst topology is untouched, and the last
layer coincides with the plate boundary node-for-node. Note
$t_B \ge d_{\min} > r_\text{cap}$ for every ray, so transition layers always
have positive thickness.

---

## 5. Angular layout: face clustering + corner rays

Stations are generated from a uniform parameter $u\in[-1,1]$ via a sine
stretch with weight $b=$ `face_bias` (default 0.5):

$$\theta(u)=\pi\big[(1-b)\,u + b\,\sin(\tfrac{\pi}{2}u)\big].$$

The derivative of $\sin(\pi u/2)$ vanishes at $u=\pm1$, so stations crowd
toward $\theta=\pm\pi$ — **the crack faces** — exactly where the COD is
evaluated and the faces' free-surface gradients live. $b=0$ recovers a
uniform fan; $b\le0.95$ keeps the face sectors from degenerating.

The four local corner directions
$\theta_c=\operatorname{wrap}\big(\operatorname{atan2}(c_y-T_y,\,c_x-T_x)-\beta\big)$
are then **snapped onto the nearest interior station** (if within 35 % of the
local spacing — avoids sliver sectors) or **inserted** otherwise. This
guarantees every outer-boundary sector lies on a single plate edge, so the
boundary is covered with straight, traction-integrable edges.

The rays $\theta=-\pi$ (lower face) and $\theta=+\pi$ (upper face) are
geometrically coincident but keyed separately in the node registry → two
independent node columns → the crack can open. The mouth node is also
duplicated (the faces separate right up to the boundary).

---

## 6. Node assignment

Same cell convention as before: the element between layers $k,k{+}1$ and rays
$j,j{+}1$ gets

| Local | Position | Note |
|:---:|:---|:---|
| 1 | layer $k$, ray $j$ | tip if $k=0$ |
| 2 | layer $k{+}1$, ray $j$ | |
| 3 | layer $k{+}1$, ray $j{+}1$ | |
| 4 | layer $k$, ray $j{+}1$ | tip if $k=0$ |
| 5 | radial mid, ray $j$ | **quarter point** $r_1/4$ if $k=0$ |
| 6 | outer arc mid | |
| 7 | radial mid, ray $j{+}1$ | **quarter point** if $k=0$ |
| 8 | inner arc mid | tip if $k=0$ |

Arc mid-nodes sit at the mid-angle: at the circular radii in zone 1, and at
the blended radius $r_\text{cap}+(t_B(\varphi_{j+1/2})-r_\text{cap})\,\ell/n_t$
in the transition band (last layer ⇒ exactly the boundary midpoint of the
edge, which is straight because no sector spans a corner).

**Crack-face pairs.** During generation the matched (lower, upper) node pairs
on the two face rays are recorded with their radius as
`info['face_pairs'] = [(r, lower_id, upper_id), ...]` — consumed directly by
`K_by_cod_extrapolation`.

---

## 7. Quality control and parameters

`mesh_quality(nodes, elements, tip_id)` reports worst/mean corner-edge aspect
ratio and extreme corner angles over all **non-singular** elements (the
collapsed core is degenerate by design). Typical defaults
(`n_sectors=24, growth=1.35, face_bias=0.5`, 312 elements):

```
aspect max ≈ 3.8, mean ≈ 1.6, corner angles ≈ 31°–143°
```

with the maxima occurring only in the transition band.

| Parameter | Default | Effect |
|---|---|---|
| `r1` | `a/15` | singular-core radius; smaller ⇒ more tip resolution |
| `growth` | 1.35 | radial geometric ratio (1.2 fine … 1.6 coarse) |
| `n_sectors` | 24 | angular resolution |
| `face_bias` | 0.5 | clustering toward crack faces (0 = uniform) |
| `n_transition` | 3 | distortion budget of the far field |
| `cap_frac` | 0.75 | end of the circular zone, as fraction of $d_{\min}$ |
| `beta` | 0 | crack inclination [rad] about the mouth |

The interaction-integral q-ring should live inside the circular zone:
`r_in, r_out` as fractions of `info['r_cap']` (driver default 0.35/0.85).

---

## 8. Measured impact

Same solver, same extraction (after the integrand fix), SENT $a/W=0.3$:

| Mesh | Elements | $K_I$ vs handbook | Domain spread |
|---|---|---|---|
| morphed rosette (old) | 36 | −87 % | — |
| graded sunburst | 312 | +2.98 % (square plate physics, see plan §5) | 0.38 % |
| graded sunburst, refined | 612 | +3.11 % (Δ = 0.13 % ⇒ converged) | 0.37 % |
| graded sunburst, $H=3W$ | 364 | −1.53 % (handbook geometry) | 0.45 % |

$K_{II}$ at β=0 on the tall plate: $\sim 10^{-5} K_I$ (mode purity check).

## 9. Suggested exercises

1. Prove the quarter-point map produces the $r^{-1/2}$ strain singularity.
2. Set `face_bias=0` and re-run the COD extrapolation — quantify the loss of
   accuracy in the fitted intercept.
3. Replace the geometric radii with the old power law $r_k\propto k^{\text{bias}}$
   and compare `mesh_quality` and the domain spread of $K_I$.
4. Rotate the crack (`--beta`) and verify the mesh stays conforming; find the
   largest |β| the generator accepts and explain which constraint fails first.
