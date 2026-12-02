# Straight-field-line coordinate plots

For a rotatable 3D height mesh with flux/iota selection and a blend slider, see
[Interactive straight-angle height mesh](straight_angle_mesh.md).

The additional diagnostic plots show periodic Fourier cross-sections and
`SL_NTHETA` lines of constant straight-field-line poloidal angle. Enable them
in the normal flux calculator JSON:

```json
{
  "PLOT_STRAIGHT_ANGLE": true,
  "SL_NTHETA": 16
}
```

The active `input_files/flux_calc/flux_calc_inputs.json` enables 16 lines.
`NTHETA` still specifies the original flux-calculator output mesh. The new
plot is independent of `PLOT_ALL` and does not alter flux integration or its
saved meshes. The vacuum vessel is drawn at the field's minor radius, with
fixed axis limits across planes. Light-gray curves reuse the production
geometric contour reconstruction, including the original island-center shifts,
without integrating flux. They remain visible even when the angle map fails.
Dark-gray curves are the new parametric Fourier fits in straight angle. Colored curves
join equal straight-angle samples on adjacent accepted, nested sections.

To regenerate only this diagnostic from saved Poincare crossings:

```bash
MPLCONFIGDIR=/tmp/illiad-mplconfig OPENBLAS_NUM_THREADS=1 \
  conda run --no-capture-output -n testenv \
  python -m misc_scripts.plot_straight_field_coordinates \
  --inputs input_files/flux_calc/flux_calc_inputs.json --n-theta 16
```

Optionally add `--planes 36 180` for a smaller comparison. This command writes
only the `straight_angle` products; it performs no magnetic-field loading or
flux integration. BLAS threading is limited in the example to avoid overhead
from many small least-squares fits; this does not change resolution.

## Source and implementation

Source: I. Predebon et al., *Plasma Phys. Control. Fusion* **60** (2018) 045003,
[local PDF](Predebon_2018_FluxSurfaceMethod.pdf), sections 2.1–2.4,
equations (3)–(6). The paper constructs a straight angle from **unwrapped
toroidal progression**, not by scaling geometric poloidal angle. It requires
separate domains of nested conserved surfaces and excludes chaotic layers.

The implementation follows the return-map construction with these explicit
numerical adaptations:

1. Preserve chronological crossing indices. For a q-lobe chain, take every
   qth crossing to obtain successive returns to one lobe. The existing island
   detector supplies q. This q-return extension goes beyond the paper's
   illustrated m=1 island cases; each lobe has its own coordinate chart.
2. Calculate squared distance from a sampled outboard extremum. Interpolate
   distance versus return index with a cubic spline, locate near-reference
   minima, and average reciprocal return intervals as in equation (4).
   Minima farther than 15% of the maximum squared distance are excluded,
   avoiding inboard minima where they are distinguishable. Multiple spline
   extrema separated by less than one sample are merged because they cannot
   be resolved as separate returns.
3. Refine the frequency by minimizing positional residuals of a periodic
   Fourier fit. Geometric winding, equation (3), identifies the initial
   frequency basin; it is not used as the final angle. This refinement is
   an addition to the paper: a small frequency error accumulates over the
   hundreds of saved returns and scrambles equation (6)'s ordering.
4. Assign `theta_sl = 2*pi*f_return*(j/q + delta_phi/(2*pi*q)) - phase_origin`,
   modulo `2*pi`, where j is the original chronological crossing index and
   delta_phi is the directed displacement from the logged launch plane.
   A q-lobe return thus spans q toroidal turns. The reported local slope is
   `iota_sl = SL_TOROIDAL_DIRECTION*f_return/q`. It is not the global rational
   rotational transform used by the island detector.
5. Fit **both coordinates** `(R-R0, Z)` as periodic Fourier functions of this
   angle. Parametric curves allow concave island shapes that a single-valued
   radius about the global axis cannot represent. This substitutes a
   regularized Fourier fit for section 2.3's parametric spline.

One accepted lobe sets the frequency for a given surface and q; every subsequent
lobe and toroidal plane must fit that same frequency. The phase origin is set
at a fitted maximum-R point on the first accepted reference plane for each
surface/lobe, then kept fixed on all subsequent planes. A surface-dependent
constant offset is allowed without changing `dtheta_sl/dphi`; choosing a new
offset independently on every plane would not be allowed. The reference plane
and phase origin are recorded. Changing the requested plane order can change
this gauge, so use the same plane order when comparing runs.

## Controls and validation

| Input | Default | Meaning |
| --- | --- | --- |
| `PLOT_STRAIGHT_ANGLE` | `false` | Enable the new diagnostic during flux calculation. |
| `SL_NTHETA` | `16` | Number of equally spaced angle levels, without a duplicate 360-degree line. |
| `SL_MODES` | `8` | Highest Fourier harmonic in each Cartesian cross-section coordinate. |
| `SL_REGULARIZATION` | `1e-8` | m^4 curvature penalty, with sample-count normalization. |
| `SL_MAX_REL_ERROR` | `0.03` | Maximum held-out RMS position error divided by the bounding-box diagonal. |
| `SL_MAX_POINTS` | `null` | Uncapped by default; a positive integer keeps only the first N consecutive crossings per field line and phi plane for straight-angle fitting. Applied before island-lobe splitting, multiplied by the lobe count for islands. |
| `SL_TOROIDAL_DIRECTION` | `1` | Sign of computational toroidal progression in the saved ordered trace. |

The cap affects only straight-angle reconstruction, including frequency estimation and
held-out validation. Geometric contours and flux integration continue to use all
points. Each island lobe receives up to its regional cap (the chain cap is M times that value); insufficient
samples still cause rejection. This truncates history, rather than thinning it.
For example, set `"SL_MAX_POINTS": 512` to use the first 512 crossings, or
`null` to use all crossings. `"SL_MAX_REL_ERROR": 0.03` means 3%.

The default direction is for forward increasing-phi data. Reverse progression
requires `-1`; it is an explicit assumption, not inferred from sorted points.
The source must log `DOUBLE_LINE=False`: legacy concatenated forward/backward
arrays have no per-crossing direction/transit metadata. Missing interior
crossings also cause rejection rather than silently renumbering the data.

Once a frequency is established, later planes do not repeat the distance-minimum
frequency-estimation test. That test depends on section shape and can fail on a
regular surface whose geometric contour is easy to fit. Later planes still
have to predict their held-out positions and provide adequate angle coverage.
Counts in the plot title distinguish geometric contours from accepted/rejected
angle maps; island lobes count separately. Counts can vary when island detection,
coverage, or positional errors vary with phi, and rejection does not hide the
separately reconstructed geometric fit.

This implementation supports the **unaliased, zero-integer-turn branch** of the
local return map, with frequency less than half a poloidal turn per return.
It does not implement the paper's integer-turn recovery in equation (5).
Single-plane samples cannot exclude hidden complete turns; the user must
establish the branch from sufficiently resolved tracing. This restriction is
particularly important for configurations with high rotational transform.

At least `max(80, 6*(2*SL_MODES+1))` crossings per lobe and four local turns
are required. The return-minimum estimate is now diagnostic only: missing
minima or disagreement with geometric winding does not reject the mapping.
Frequency refinement starts from the winding estimate and must still pass
the positional, stability, and coverage checks below. This bypass is an
explicit departure from relying on equation (4) for the final frequency. A fit
learned from the first 70% of crossings must predict the last 30% within the
selected error threshold. Full-history frequency refinement may accumulate
at most 0.15 rad relative to the training estimate, and the phase coverage
may not have a gap larger than 90 degrees. These are numerical acceptance
checks, not a proof of integrability or an independent field-model validation.

Rejected sections remain gaps. Connections also stop at changes in q,
chronological lobe identity, missing surface indices, or loss of nesting
between sampled Fourier contours. Straight segments between accepted surfaces
are only a plotting interpolation: no volume coordinates, Jacobian, or metric
tensor are constructed. Regions near separatrices often lack the sampling
needed for this reconstruction, as the paper discusses. A rejection does not
by itself establish that a surface is chaotic; insufficient return-time
resolution can reject regular surfaces too.

## Outputs

Under `output/<ANLYS_DIR>/`:

* `plots/<ANLYS_SUBDIR>/straight_angle/Coordinates_NNN.png` and `.pdf`:
  Fourier contours and colored constant-angle lines at each requested plane.
* `data/<ANLYS_SUBDIR>/straight_angle/Coordinates_NNN.npz`: angle levels,
  surface/q/lobe identifiers, Fourier coefficients, and sampled coordinate
  points. Coordinates are `(R-R0, Z)` in metres. Coefficient order is constant,
  cosine harmonics 1..M, sine harmonics 1..M, with one column per coordinate.
* `data/<ANLYS_SUBDIR>/straight_angle/diagnostics.json`: accepted/rejected
  sections, reasons, coarse and refined frequencies, held-out residuals,
  coverage, phase origins, reference planes, and configuration.

Running again replaces these diagnostic products for the requested planes.
The JSON describes only the current invocation; old images of unrequested
planes can remain in the directory.

Tests in `tests/test_straight_angle.py` cover a known nonlinear geometric-angle
mapping, a concave contour, sparse/unstable input rejection, merged-direction
rejection, and three-lobe coordinate output. Use the same dependency-complete
environment as the flux calculator.

## Many phi planes and persistent exports

`FLUX_DISK_CACHE` defaults to `true`. Flux-calc retains one geometric contour
plane and one surface point-mesh block at a time, spilling the remaining data
to temporary files under the run's data directory. Poincare inputs are read via
read-only memory mapping. This trades disk space and I/O for RAM without changing
sample counts, float64 precision, fitting, or final POINTmesh array formats.
Set it to `false` to restore in-memory storage. Use an output directory on a real
disk rather than a RAM-backed filesystem. Cache directories are removed when the
calculator is released or the process exits normally; after a forced kill,
leftover `illiad-flux-*` directories may be removed once no run is using them.
The magnetic field and current plane's fitting/plotting still consume RAM.

Every accepted surface/lobe is already persisted per plane in
`data/<subanalysis>/straight_angle/Coordinates_NNN.npz`. The full Fourier
coefficients, surface/q/lobe IDs, and uniform theta_sl samples are saved, so
later tools can resample at any poloidal resolution without tracing or fitting.
New files also include explicit `phi_deg` and `major_radius_m` metadata.
`diagnostics.json` retains acceptance reasons, frequency, and phase references.
It is streamed to disk to avoid a second large serialized copy in RAM.
`coverage.json` lists processed phi planes and surfaces whose entire lobe set
was accepted at every processed plane. This means every requested/processed
plane, not necessarily full 360-degree coverage. Existing per-plane files remain
readable. Reusing a subanalysis can leave old files for unrequested planes;
consult the current diagnostics/coverage index rather than inferring coverage
from directory contents alone.

The STL exporter now defaults to saved straight-angle coordinates:

```bash
python misc_scripts/export_flux_surface.py \
  output/IOTA3_1000sp_atol1e-9/data/LCFS36_f32_4err500/straight_angle \
  --surface-index 45 --nphi 20 --ntheta 180 --output output/surface45_sl.stl
```

It evaluates the Fourier map at `theta_sl = 2*pi*k/ntheta` and connects identical
angle indices across planes. It retains the established clockwise computational
phi convention, 18-degree CAD rotation, and millimeter STL coordinates. All
selected planes must have an accepted single-loop (`q=1`) map. Missing fits,
missing planes, and island chains are errors; no geometric fallback or missing
plane interpolation occurs. `--nphi` must divide 360; `Coordinates_360.npz` can
supply the periodic zero plane. `--angle geometric` with a Poincare directory
explicitly restores the previous geometric-angle spline export.

Validation: targeted cache round-trip and analytic Fourier-sampling/closed-mesh
tests, plus a real saved 20-plane IOTA3 surface export. A synthetic 40-surface,
360-plane, 1080-point storage check reduced process peak RSS from about 650 MiB
to 419 MiB in testenv. This is not a full 360-plane flux/field memory benchmark.

## Regions, axes, and run statistics

Each plane is classified using detected lobe multiplicity: `island` means M > 1;
regular contours outside the island interval are `outer`, and those inside the
last island surface are `inner` (surface indices increase inward). With no
islands all contours are `inner`. Regular contours between multiple detected
chains use outer-region controls. Classification can change with phi; it is
recorded rather than presumed identical across all sections.

| Input | Default | Meaning |
| --- | --- | --- |
| `FOURIER_MODES` | 24 | Base geometric Fourier harmonics. |
| `FOURIER_MODES_INNER` | null | Inherit base modes unless explicitly set. |
| `FOURIER_MODES_OUTER` | null | Inherit base modes unless explicitly set. |
| `FOURIER_MODES_ISLAND` | 48 | Geometric Fourier harmonics per island lobe. |
| `SL_MAX_POINTS_INNER` | null | Inherit `SL_MAX_POINTS`. |
| `SL_MAX_POINTS_OUTER` | null | Inherit `SL_MAX_POINTS`. |
| `SL_MAX_POINTS_ISLAND` | null | Inherit `SL_MAX_POINTS`, interpreted per lobe. |

For an M-lobe island, the selected island cap is multiplied by M **before**
chronological splitting. Available points naturally limit the resulting count.
For example, base `SL_MAX_POINTS=600`, inner/outer overrides of 200, and a null
island override give 200 crossings for regular contours and up to M*600 for an
island chain. Null base plus null regional override is uncapped. This replaces
the former cap-per-whole-chain behavior. Minimum sample and acceptance checks
still apply. `SL_MODES` remains a separate parameter for the parametric
straight-angle Fourier map, default 8; `FOURIER_MODES_*` controls geometric
radius fits. Higher resolution is not guaranteed to improve acceptance.

With `SURFACE_FIT=fourier`, island lobes now also use the periodic geometric
Fourier fitter about their shared island-axis estimates. They must be
star-shaped in that local frame and satisfy coverage/rank/positivity checks.
There is no silent spline fallback. `SURFACE_FIT=spline` retains spline fitting
for all regions. This supersedes the older regular-surface-only Fourier policy.

The magnetic-axis estimate comes from the axis trace. Island-axis estimates
come from the smallest detected contour for each lobe multiplicity, as in the
geometric reconstruction. They are proxies for O-points, not independently
solved periodic orbits. Straight-angle frequency initialization uses these
shared axes (matching lobes spatially); the final frequency is still refined
and validated against chronological crossings. The measured global iota profile
now winds about the shared magnetic axis rather than each contour's bounding-box
center. The global normalization remains LCFS=0 and magnetic axis=1; island axes
are marked at their reference surface indices, not separately renormalized.

Axes are marked on normal polar contour plots, straight-angle plots, parameter
cross-sections, and profile comparisons. Axis metadata and region labels are
saved alongside coordinate/profile data; full flux runs also save `axes.json`.

At completion, both terminal and log receive per-surface counts across phi:
geometry fit success/failure and interpolation validity for flux-calc, plus
straight-angle success/failure (a plane succeeds only if **all** lobes succeed).
The final axis trace is excluded from straight-angle solves. Machine-readable
`surface_statistics.json` files are saved in the subanalysis data directory and
its `straight_angle` directory; the latter includes rejection reasons. The
plot-only straight-angle script writes `straightAngle.log` and the same angle
statistics without rerunning flux integration.

### Winding and island-axis regression correction

For strongly distorted cross-sections, consecutive geometric angle changes can
exceed pi even when rotational transform is below 0.5. Direct `unwrap(theta)`
can then count the wrong number of turns and spuriously classify a regular
surface as a low-order island chain. Winding initialization now uses empirical
angular ranks about the **same shared axis** for contours covering that axis;
this changes the phase estimate, not the axis location. For contours with an
angular gap of at least pi, ordinary unwrapping is retained. The rank transform
is only a frequency initializer, not the final straight-angle coordinate.
Cartesian training/held-out errors and frequency-stability checks remain active.
The same winding estimator is used for the global iota diagnostic. A near-rational
iota alone no longer establishes islands: q-strided groups must also be angularly
localized rather than each covering the magnetic axis.

Axis estimation retains the Cartesian centroid; it no longer overwrites its
radius with samples near the contour boundary. Unsplit contours have zero local
center in the magnetic-axis frame. Island lobes are matched one-to-one to reference
axes by spatial distance, rather than assuming identical chronological lobe indices
on every surface. Straight-angle fits still keep original crossing indices.

Requested geometric Fourier modes now act as a ceiling when the sampled angular
basis is rank deficient. The calculator halves the count until the basis passes
or the minimum is reached; every reduction is logged and diagnostics record
`requested_modes` and effective `modes`. This does not relax coverage, input-count,
or positive-radius checks, nor change SL_MODES or straight-angle tolerances.
