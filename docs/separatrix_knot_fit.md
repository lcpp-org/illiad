# Single-plane Fourier torus-knot separatrix experiment

`misc_scripts/fit_separatrix_knot.py` reads one existing Poincare plane and
plots the saved surfaces, magnetic axis, estimated island O-points, a candidate
separatrix, and its candidate X-points. It does not trace field lines, construct
a flux mesh, or load the magnetic field. The experiment is independent of the
production flux calculator.

## Run

From the repository root:

```bash
env MPLCONFIGDIR=/tmp/illiad-mplconfig OPENBLAS_NUM_THREADS=1 \
  conda run -n testenv python -m misc_scripts.fit_separatrix_knot \
  --analysis IOTA3_1000sp_atol1e-9 --phi 180 --m 3 \
  --subanalysis separatrix_knot_example
```

The initial selection on this dataset is inner surface 76, outer surface 53,
island boundary 54, and island-axis reference surface 63. All indices are
zero-based. Override them with `--inner-surface`, `--outer-surface`,
`--island-surfaces 54 75`, and `--island-axis-surface`. `--modes` (default 4)
controls the number of harmonics; `--regularization` penalizes Fourier
curvature (default 1e-4). These change model flexibility, not tracing resolution.
`--bound-weight` (default 10) controls the additional penalty for putting
regular-bound points inside the candidate islands, or island points outside.

Outputs are `output/<analysis>/plots/<subanalysis>/separatrix_phiNNN.png`
and `output/<analysis>/data/<subanalysis>/separatrix_phiNNN.npz/.json`.
The NPZ includes coefficients, fitted levels, selected crossing arrays, axes,
candidate curves and X-points, all in metres where dimensional. The JSON
records input options, source SHA256, automatic selections and fit diagnostics.
Existing outputs are not overwritten; choose a fresh subanalysis for each fit.

## Correcting O-points with saved straight-angle loops

Supply the subanalysis containing the accepted straight-field-line coordinate
fits to enable the nested-loop correction:

```bash
env MPLCONFIGDIR=/tmp/illiad-mplconfig OPENBLAS_NUM_THREADS=1 \
  conda run -n testenv python -m misc_scripts.fit_separatrix_knot \
  --analysis IOTA3_1000sp_atol1e-9 --phi 180 --m 3 \
  --straight-angle-subanalysis LCFS40_56_180phi \
  --subanalysis separatrix_corrected_o_points
```

This reads `data/<straight-angle-subanalysis>/straight_angle/Coordinates_180.npz`
and its `diagnostics.json`. The source is explicit so that multiple coordinate
reconstructions cannot be silently mixed. Without this option the original
smallest-loop centroid method remains available for comparison. It is mutually
exclusive with `--o-points`, which continues to supply exact anchors.

For each island, the correction takes the constant Cartesian Fourier
coefficient of several small accepted loops: the average position over straight
angle. It computes enclosed area analytically from their Fourier coefficients
and fits each mean-position coordinate as a linear function of area. The
zero-area intercept estimates the O-point. A finite asymmetric loop's mean is
not generally its O-point; the extrapolation, rather than resampling one loop,
provides the correction. Area is a geometric size variable, not a flux/action
measurement. The linear model is a local small-loop approximation.

`--o-point-loops` defaults to 5 and selects up to that many smallest nested
loops per island. At least three distinct areas spanning a factor of 1.25 are
required. Only complete accepted m-lobe surfaces in the selected island band
participate. Lobes are matched one-to-one by spatial position, not by labels or
crossing offsets. Sampled contours must contain their means and the preceding
smaller contour; the extrapolated point must lie inside the smallest selected
loop. These finite-grid nesting checks are not a topology proof. An unavailable
or inadequate correction raises an error instead of silently reverting to a
centroid.

The code verifies the plane and reproduces each saved fit's chronological
positional RMS against the current raw crossings (2% relative tolerance,
1 nm absolute tolerance). This consistency check compensates for legacy
straight-angle files lacking input-array hashes; it is not proof of identical
source provenance. The correction report records hashes of both coordinate
and diagnostic files, selected surfaces, areas, means, rejected candidates,
and subset extrapolations. The ordinary report also hashes the raw input.

The O-point uncertainty scale is the largest of the intercept standard-error
norm, changes when omitting loops or using smaller prefixes (at least three
loops), selected loops' fit/held-out RMS errors, and
`--o-point-uncertainty-floor-mm` (default 0.05 mm). This is a conservative
sensitivity scale, **not a calibrated confidence interval**; the floor is
editable. Limited small-loop coverage can still leave systematic extrapolation
bias that this scale does not capture.

The separatrix optimizer may move each estimated O-point. A Cartesian residual
`(fitted-estimated)/uncertainty` penalizes that motion, and each coordinate is
bounded to three uncertainty scales. The model's O-points remain exact minima
at the adjusted positions. JSON and NPZ outputs retain the original centroids,
extrapolated estimates, uncertainties, and fitted O-points; the JSON also gives
the fit displacement. The plot overlays the original centroids for comparison.
Fourier modes, regularization, selected separatrix bounds, and the magnetic
axis estimate are unchanged by this option. No field-line tracing is added.

At 180 degrees on IOTA3, using `LCFS40_56_180phi`, the five selected surfaces
are 63, 64, 62, 65, and 61 (in ascending area). The three initial O-point
corrections are 1.321, 0.906, and 0.900 mm; their uncertainty scales are 0.100,
0.050, and 0.050 mm. With four modes and otherwise default settings, the
correction **does not improve the separatrix bounds**:

| Bound | Centroid radial RMS (mm) | Corrected radial RMS (mm) | Centroid maximum side error (mm) | Corrected maximum side error (mm) |
| --- | ---: | ---: | ---: | ---: |
| Inner, 76 | 0.871 | 2.164 | 0.160 | 0.485 |
| Outer, 53 | 1.337 | 2.215 | 1.413 | 2.680 |
| Island, 54 | 1.214 | 1.770 | 1.037 | 2.060 |

The optimizer moves the extrapolated estimates by only 0.00245, 0.00022, and
0.00023 mm. These are geometric model diagnostics, not validation of the true
O-points. The improvement of the axis-reference loop's radial RMS (1.237 to
1.035 mm) does not resolve the poorer separatrix-bound agreement. Reports and
plots are saved in `separatrix_opoint_centroid_check` and
`separatrix_opoint_corrected_check` under the analysis's data/plots directories.

## Model and fit

Use polar coordinates `(r, theta)` about the magnetic axis on the selected
plane. Plot coordinates are `X=R-R0, Z`, matching the stored minor-polar
coordinates; phi is the saved computational angle, without a wall-display
rotation. Define a monotone angular map and an effective radial coordinate:

```text
u(theta) = theta + D(theta)
p = [r - C(u)] / A(u)
H_eff(p,u) = p^2 - cos^2(m*u/2)
```

`C(u)`, `log(A(u)/scale)`, and `D(theta)` are Fourier series, with coefficient
order `[constant, cos(1), sin(1), cos(2), sin(2), ...]`. `scale` is the mean
O-point radius. Positivity of A is automatic. The angular map is checked for
folds, and the candidate radius must remain positive.

The m model O-points fix `u=2*pi*j/m` and `C(u)=r_O[j]` exactly, giving stationary
minima with `H_eff=-1`. The magnetic axis defines the polar origin; this is an
annular island model, not a global Hamiltonian extending through that origin.
The magnetic-axis default is the mean Cartesian position of the last saved
surface. Without the straight-angle correction, island axes are means of the
smallest resolved island loops, measured by average radius about each loop's
mean. These are estimates, not solved
periodic orbits. Supply `--magnetic-axis X Z` and `--o-points points.json`
(a JSON array of m `[X,Z]` pairs in metres) when better estimates are available.

The script separates saved crossings by their transit index modulo m and
requires angularly separated lobes. The broadest island surface supplies the
default island bound; the smallest supplies the O-point reference. Nearest
well-covered regular contours on either side supply the inner and outer
bounds. More than one island band requires an explicit selection. This
assumes saved order actually cycles through the lobes, with no missing
interior crossings; it does not infer a return map.

Nonlinear least squares fits one constant H level per selected surface:
positive levels for inner/outer contours, and levels in (-1,0) for island
contours. Both bounding contours and the axis-reference loops participate in
the fit. Each contour has unit angular-cell weight, divided equally among its
lobes, so repeated visits do not dominate just by their sample count. Fourier
coefficients have an n^4 curvature penalty. The separatrix's position relative
to every selected bound, regular-contour radial sides, positive candidate
radii, and angular-map monotonicity have soft penalties;
folded maps and nonpositive candidate radii are rejected after fitting.

At H_eff=0 the smooth signed branches are

```text
r(u) = C(u) +/- A(u)*cos(m*u/2),  theta = inverse_map(u).
```

This is a deformed planar projection of a (2,m) torus knot/link. For odd m,
follow the plus branch over `0 <= u <= 4*pi`: the second revolution supplies
the other radial branch and the single closed curve intersects itself. For
even m, follow both signs over `0 <= u <= 2*pi`: two closed curves intersect.
The m intersections at `u=(2*j+1)*pi/m` are model saddle/X-points. The entire
zero-level curve is the candidate separatrix; its intersections are the
X-points, not the full separatrix. No sharp individual lobe boundary needs a
Fourier fit. This is a projected construction, not a claim that the physical
3D magnetic field lines are torus knots.

## What the Hamiltonian means

This is an inferred **geometric effective invariant**, using an integrable
pendulum assumption near a single resonance. The deformation to `(p,u)` is
not established as a canonical flux-coordinate transformation. Its levels
and normalization do not determine physical flux, rotational transform, or
field-line speed.

In a general three-dimensional magnetic field the field-line Hamiltonian
depends on toroidal angle, which acts as time. One plane of B values gives
instantaneous field-line slopes, not the full return map. An O-point is a
periodic orbit of that map; it need not have zero poloidal B at this plane.
Likewise, the projected poloidal B is not generally tangent to a surface's
fixed-phi cross section: that section can move with phi. Imposing either of
those conditions here would introduce an unjustified symmetry assumption.
Knowing the O-points therefore does not uniquely recover the actual
Hamiltonian or its separatrix from this plane. Under a justified helical
symmetry or with additional toroidal information, B could supply further
constraints; this first experiment does not assume those inputs.

For the field-line Hamiltonian and resonant-pendulum background, see
[Viana, Mugnaine and Caldas (2023), Physics of Plasmas 30, 090901](https://doi.org/10.1063/5.0170345).
The single-plane identifiability limitation above is the reason for using
an explicitly approximate geometric model in this script.

## Assessing a fit

The fit already uses the **saved Poincare coordinates directly** for every
bounding-surface penalty and invariant-level residual. It never fits Fourier
curves to those reference surfaces; only the candidate model uses Fourier
coefficients. Invariant-level residuals remain model-dependent and are
separate from the raw-boundary geometry checks below.

`raw_boundary_diagnostics` in the JSON compares the candidate against closed
straight-segment contours through the saved points. Regular contours are
ordered by angle about the magnetic axis; each island lobe is ordered
separately about its corresponding estimated/supplied O-point (matched
one-to-one by spatial proximity). There is no smoothing or Fourier fit. These
ordered reference contours are also saved in the NPZ as
`raw_boundary_<surface>_lobe_<lobe>_xy`.

For each candidate branch and reference contour, the report gives:

- Minimum Euclidean distance between their line segments, zero if they touch
  or cross; this is different from the radial residual below.
- Number of intersecting segment pairs, including endpoint contacts and
  collinear overlaps. This is not a count of unique transverse crossings.
- Maximum sampled candidate-vertex incursion depth and violating vertex
  fraction: the candidate must stay outside the inner surface and each island
  contour, and inside the outer surface.
- Largest reference angular sampling gap and chord length, so sparse regions
  remain visible in the diagnostics.

These checks use the 4097 vertices per candidate branch used for plotting.
Intersection and minimum-distance checks include entire segments; incursion
depth is sampled at vertices and can miss its maximum between vertices.
Angular ordering assumes each reference loop is star-shaped about its local
centre. Straight chords approximate the gaps between measured crossings;
they are not additional measured points or proof of the true boundary there.
As a conservative resolution check, a contour with an angular gap of at least
90 degrees or a chord of at least 25% of its bounding-box diagonal is marked
`geometry_status: unresolved`, and its polygon metrics are omitted. These
heuristic thresholds flag both missing samples and failures of angular
ordering on strongly curved loops; passing them does not certify ordering.
The saved proposed polygon remains available for inspection. In particular,
the right-hand island of surface 54 fails the chord check on the example
plane, so it must not be treated as a confirmed boundary intersection.
The new geometric checks are diagnostics; the optimizer still uses its
existing penalties evaluated directly at all saved points.

The JSON gives invariant RMS, a radial residual in mm, the fraction of points
outside their fitted level's allowed angular extent, and the fraction on the
wrong side of H_eff=0, including the maximum radial violation in mm.
The radial residual compares `abs(r-C)` to
`A*sqrt(max(cos^2+h,0))`; it is not an orthogonal distance and is not meaningful
as an exact level-contour distance where the allowed-angle check fails.
Bounds participate in least squares, so they are not guaranteed to bracket
the resulting curve point by point. Violations are reported explicitly.

Even a small residual cannot establish a true dynamical separatrix or resolve
separatrix splitting/stochastic layers. Change selected surfaces, Fourier
order, regularization and O-point estimates to assess sensitivity. Synthetic
tests check exact-model recovery and both odd/even topology; the real-plane
plot is a geometric experiment, not independent magnetic-field validation.

The initial four-mode, default-weight run on IOTA3 at 180 degrees gives radial
RMS residuals of 0.87 mm (inner 76), 1.34 mm (outer 53), 1.21 mm (island 54),
and 1.24 mm (O-point reference 63). Maximum separatrix-side violations are
0.16, 1.41, and 1.04 mm for the three bounds respectively. About 41% of island
54's points fall outside their fitted level's allowed angular extent, so the
single effective invariant is only an approximate description of these data.
A six-mode sensitivity run reduced some RMS residuals but increased the
largest island-side violation to 1.75 mm; it did not establish convergence.
