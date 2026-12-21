# v2.0 analysis I/O contract

All four workflows resolve nested JSON with `illiad.config.resolve_config`
and publish through `StagePaths` and `illiad.manifest`. **Schema 3 breaks
compatibility with previous inputs and output trees.** Start in a fresh root
with the [current templates](../input_files). 

## Magnetic basis generation

Run `illiad fieldsolver input_files/v2_fieldsolver.example.json` from a
directory containing the source distribution's `input_files/` resources.
[HIDRA](../illiad/_hidra.py) defines major radius 0.72 m, minor radius 0.19 m
and magnetic periodicity `[0, 1, 5]`. The solver records this `GEOMETRY` in
the basis manifest. Choose numerical settings independently.

| `FIELDSOLVER` key | Contract |
| --- | --- |
| `MESH_SIZE` | Positive integer radial, poloidal and toroidal counts. Use at least two radial nodes and full-turn angular counts divisible by their periods. |
| `COIL_FILE` | WEGA-format file relative to the invocation directory or an absolute path. |
| `COIL_SETS` | Nonempty list of distinct sets. Each entry has an exact `LABEL`, finite nonzero signed `REFERENCE_CURRENT_A` in amperes and optional `PHI_OFFSET_DEG` (default 0). |

`toroidal_field`, `Helix` and `Vertical_Field_Coil` produce `tor.npy`,
`hel.npy` and `vert.npy` respectively. Magnetic analyses require the first
two families. A nonzero vertical current also requires the third.

The supported geometry has `periods N`, `begin filament`, and `mirror NIL`
headers and a final `end`. Each retained vertex is ASCII text with Cartesian
`x y z` in metres and a consistent finite nonzero signed turn weight. A tagged
`x y z 0 group label` record closes each filament. The marker must be within
`2e-6` m of the first vertex and is excluded from the polygon. Each filament
needs at least three distinct vertices with no zero-length segments. The
solver inserts one last-to-first segment and uses the vertices in file order.
The file contains the complete windings. The periods header supplies no
additional copies.

The solver multiplies the file's signed turn weight by the signed reference
current, with positive current following the listed vertex order when the turn
weight is positive. Each basis contains only that coil set's raw field in
tesla. Operating currents in kA, fitted gains, machine polarity and the
laboratory Cartesian error field enter during magnetic assembly. The default
vertical polarity is a coil-file convention pending verification against
HIDRA power-supply measurements.

`PHI_OFFSET_DEG` is a rigid rotation about +Z before direct field evaluation.
Positive angles are clockwise viewed from above, so +90° maps +X to −Y.
Finite offsets are reduced to the interval `[-180, 180)` degrees. Effective
zero leaves the vertices untouched. A rigid rotation preserves the set's
toroidal rotational symmetry.

The Warp midpoint Biot–Savart solver evaluates the field on CPU
or CUDA. Mesh coordinates use float32, with float64 filament coordinates and float64 field accumulation.
The production mesh `[191, 180, 360]` stores a field of shape
`(3, 191, 180, 72)` in `(component, r, theta, phi)` order, with `Bx, By, Bz`
in tesla. Nodes run from 0 through 0.19 m radially, 2° through 360° poloidally,
and 1° through 72° toroidally.

## Stage Directories

`StagePaths(machine, basis, bfield=None, profile=None, run=None, *, output_root=Path("output"))`
anchors a relative root to the current directory without searching or writing.
The machine is an organizational directory. Each named computational stage
has `manifest.json`, `data/`, `plots/` and `logs/`. The plots directory can be empty.

```text
output/HIDRA/
  standard/
    manifest.json
    data/{tor,hel,vert}.npy
    logs/fieldsolver.log
    magnetic/
      iota_1_3/
        manifest.json
        profiles/
          LCFS32_alpha1/
            manifest.json
            transport/
              Li_Vp40/
                manifest.json
              Li_Vp80/
                manifest.json
              Li_Vp120/
                manifest.json
      iota_1_4/
        manifest.json
  fine_mesh/
    manifest.json
```

The three lithium runs share a dimensionless profile and its normalized
electric field. Each Boris input sets its own signed `PLASMA.PLASMA_POTENTIAL`
in volts. The directory names are labels and do not set physical parameters.

Each identifier must be a single safe directory name on both Linux and
Windows. `paths.ancestors` lists stages from the basis to the immediate
parent. To relocate a hierarchy, move the complete tree, update
`ANALYSIS.OUTPUT_ROOT` and resolve again with the same identifiers.

## Nested stage inputs

Each `ANALYSIS` repeats its parent identifiers and adds its own.

| Command | Resolver stage | Required `ANALYSIS` keys |
| --- | --- | --- |
| `fieldsolver` | `fieldsolver` | `MACHINE` (`"HIDRA"`), `BASIS` |
| `poincare` | `magnetic` | Above plus `BFIELD` |
| `flux-profile` | `flux_profile` | Above plus `PROFILE` |
| `boris` | `ion_transport` | Above plus `RUN` |

For a current scan, copy the magnetic input, keep `BASIS="standard"` and
give each set of operating currents a distinct `BFIELD`, such as `iota_1_3`
and `iota_1_4`. For a mesh study, copy the solver input, change `BASIS`
to `fine_mesh` and refine `MESH_SIZE` from `[191,180,360]` to `[381,360,720]`.
Repeat the same physical case under that basis. Magnetic `SAMPLING.NPLANES`
and reconstruction `FLUX.NPHI` remain separate choices. Set `SAMPLING.NPLANES`
to 720 for direct LCFS matches on every fine target plane. For Boris, match
`INTERPOLATION.NPHI` to the full toroidal mesh count (720 on this fine mesh).

```python
from illiad.config import resolve_config

resolved = resolve_config("inputs/trace001.json", stage="ion_transport",
                          invocation_dir=working_directory)
paths = resolved.paths
configuration = resolved.configuration
```

Resolution reads the JSON, validates its contents and reads the required
completed manifests. It does not create output, open logs, run solvers or
publish a manifest. Each access to `resolved.configuration` returns a detached,
JSON-native dictionary for numerical use. The input path is available
as `resolved.input_file`. The optional `ANALYSIS.OUTPUT_ROOT` defaults to
`output`. It locates the tree at invocation time and lives in `resolved.paths`.
The saved `ANALYSIS` section contains only the stage identifiers.

Relative input JSON paths, output roots and external inputs resolve from
`invocation_dir` (default current working directory). Keep JSON outside the
output tree. Only generation needs the source coil file. Saved magnetic
references are filenames under the basis `data/` directory. The resolver
checks their headers and expands their paths in `resolved.configuration`.
Plasma fields resolve under the profile's `data/` directory or to absolute
external overrides. External gradient and plasma inputs must remain readable.

### Magnetic analysis

| Section | Writable fields and defaults |
| --- | --- |
| `MAGNETIC` currents | Signed `CURRENT_TOR=0.486`, `CURRENT_HEL=0.900`, and `CURRENT_VERT=0.0`, in kA. |
| `MAGNETIC` gains and polarity | `CONFIG_TOR`, `CONFIG_HEL`, and `CONFIG_VERT` accept finite nonnegative gains. `POLARITY_TOR`, `POLARITY_HEL`, and `POLARITY_VERT` accept `"default"` or `"reversed"` independently. |
| `MAGNETIC` error field | `ENABLE_ERRFIELD=true`. Optional `ERROR_FIELD_XYZ_T` supplies a finite uniform laboratory-frame Cartesian vector in tesla when enabled. |
| `INTEGRATION` | `SOLVER="LSODA"`, `RTOL=2.49e-12`, `ATOL=1e-8`, `SPINS=600`, `NTHREADS=-1`, `DOUBLE_LINE=false`. The supported solve_ivp methods are LSODA, RK45, RK23, DOP853, Radau and BDF. |
| `SAMPLING` | `IC_PHI_DEG=306`, `IC_THETA_DEG=180`, `START_RADIUS=0.150`, `END_RADIUS=0.020` in metres, `NLINES=53`, `NPLANES=360`. |

Launch at least two seeds, ordered from the outer radius inward and
including both endpoints.
Geometric φ increases clockwise from +X as viewed from +Z. The solver
follows +B for exactly `SPINS` toroidal revolutions or until first contact
with the vessel. With `DOUBLE_LINE=true` it also follows −B from the same
launch, applying the same limit independently.

The tracer precomputes `dR/dφ = R B_R / B_phi` and `dZ/dφ = R B_Z / B_phi`
in FP64 on the magnetic mesh and interpolates both derivatives trilinearly
in geometric `(rho, theta, phi)`. The coil field repeats in the cylindrical
basis. For a horizontal laboratory error, the tracer projects the error
vector at each node across the full torus. The nonnegative interpolation weights
sum to one, so the largest nodal speed in the R–Z plane bounds the
interpolated speed used for wall screening.

Toroidal angle must advance monotonically. Preflight requires finite
`B_phi` of one sign bounded away from zero and logs the minimum nodal
`|B_phi|`. For a horizontal laboratory field of magnitude `H`, its exact
toroidal projection differs from its linear chord by at most
`H * dphi² / 8`. If the nodal margin is too small to rule out cancellation,
preflight checks interior minima of the linear coil component plus the
exact laboratory projection along toroidal edges. This check assumes
linear interpolation of the coil field between samples. It cannot rule
out unresolved reversals in the physical field.

The solver advances in blocks of up to eight turns and samples the prescribed
plane angles directly. The optional positive `INTEGRATION.MAX_STEP_RAD`
defaults to one magnetic mesh interval, `2π / (field periods × stored
toroidal nodes)`, independent of `NPLANES`. The resolved configuration,
manifest and log record the effective limit in radians. Larger overrides
can skip localized perturbations even with many output planes.

The launch point itself is omitted. The tracer checks near-wall steps for an exit followed by re-entry
using the solver's dense trajectory. An unresolved grazing contact fails
the trace. A wall hit coincident with an output plane within roundoff
includes that crossing once.

Positive worker counts specify workers, zero requests all
CPUs and negative values subtract from the host count, with a minimum of one.
The workflow limits solver processes to the number of directional launches
and plane output processes to the smaller of nine or the plane count.
Double lines sum both turn counts for each seed. The computational angles
in `SAMPLING.PHI_DEG` span one spacing through 360° inclusive.
Index-based filenames also support subdegree magnetic sampling.

| Coil | Fitted gain | `default` sign | `reversed` sign | Named presets |
| --- | --- | --- | --- | --- |
| Toroidal | 0.9448 | +1 | −1 | `default_toroidal`, `reverse_toroidal` |
| Helical | 0.902284 | −1 | +1 | `default_helical`, `reverse_helical` |
| Vertical | 1.0 | +1 | −1 | |

Enabling `ENABLE_ERRFIELD` selects the fitted gains for omitted `CONFIG_*`
values and the fitted vector for an omitted `ERROR_FIELD_XYZ_T`. The current
fit uses 1.5654 × 10⁻⁴ T at 271.5° clockwise from laboratory +X. Update the
measurement-derived gains, magnitude and direction together in
[the HIDRA calibration module](../illiad/_hidra_calibration.py). With correction
disabled, omitted gains are 1.0 and the effective error vector is zero.
Supplying `ERROR_FIELD_XYZ_T` while disabled is an unused-input error. Explicit
coil gains and polarity settings apply in either mode. A named preset selects
the fitted gain and supplies its named polarity when `POLARITY_*` is omitted.
Replace a negative gain with its magnitude and the appropriate polarity.

Each basis is scaled by `polarity_sign × gain × (1000 × CURRENT / REFERENCE_CURRENT_A)`.
The sign of the operating current and the sign of the reference current both
enter this ratio. Both mesh backends add the effective
error vector once, after rotating the interpolated coil field into the lab
frame. The vector is independent of coil scaling and the stored sector.
Error vectors with zero horizontal components preserve the declared physical
symmetry. A nonzero horizontal component requires actual Poincaré planes for
plane matches. Boris continues to use the stored sector count to index
full-turn electric and density arrays.

NumPy and Warp sample scalar fields and Cartesian vector components in
FP64 using trilinear interpolation in geometric `(rho, theta, phi)`. For each
coordinate with fractional cell position `t`, the lower and upper factors
are `1 - t` and `t`. Their products give eight nonnegative in-cell weights
that sum to one. Adjacent cells agree on a shared face, including across
periodic seams after frame alignment. The rule reproduces constants and
functions linear in each coordinate separately, including mixed products.
Derivatives can jump at faces. The rule does not enforce zero magnetic
divergence, discrete energy conservation or conservative particle deposition.

At the vessel wall the last radial cell uses its upper node. Public magnetic
queries reject exterior points beyond roundoff. Unclamped internal trial
points retain the radial remainder in the final cell. Boris clamps exterior
samples to the wall and remaps the same corners to full-torus plasma fields.
At zero minor radius all poloidal copies must agree for a unique physical
limit. The gradient calculation can produce differing Cartesian electric
vectors there, so near-axis electric forces depend on the supplied grid.

The effective `MAGNETIC` section records the basis filenames, currents,
numeric unsigned gains, polarities, `REFERENCE_CURRENT_A_{TOR,HEL,VERT}` for
the supplied bases, signed `MULTIPLIER_{TOR,HEL,VERT}`, the effective
`ERROR_FIELD_XYZ_T`, and `STORED_MESH_COUNTS` in `(r, theta, phi)` order.
Subsequent stages check this snapshot against the named basis.

#### Basis metadata

The fieldsolver manifest records identifiers, effective geometry, full mesh,
coil source, signed currents and effective offsets in `configuration`.
`results` records `STORED_MESH_COUNTS`, `LAYOUT` (axes, components, angular
sampling and units), relative `FIELD_FILE_*` names, `SOLVER_METHOD`,
`TURN_WEIGHT_CONVENTION`, `MESH_COORDINATE_DTYPE`, `ILLIAD_VERSION` and
`COIL_FILE_SHA256`. Each entry in `results.COILS` records `FILAMENT_COUNT`,
`RETAINED_VERTEX_COUNT`, `ARRAY_DTYPE` and `NPY_SHA256`. Digests document
provenance. Consumers check the layout, shape and normalization without
rehashing the arrays. Only successful generation of every requested family
publishes a complete basis.

#### Querying the assembled field

`illiad.mesh.load_field(resolved.configuration)` takes the effective
geometry and magnetic settings from the resolver and applies the same basis
preflight and assembly as the workflows. It reads the basis files without
creating a stage directory, manifest, or Poincaré products. See the
[public Python example](PUBLIC_API.md#magnetic-field-interrogation).

#### Running and reading a magnetic stage

After generating production references in `output/HIDRA/standard/` from the invocation
directory, run

```bash
illiad poincare input_files/v2_poincare.example.json
```

The workflow checks that each supplied basis contains a finite real array on
the shared grid with shape `(3, nr, ntheta, nphi)` and at least two radial nodes.

When stdout and stderr are terminals, the progress bar updates as the parent
process consumes directional traces in launch order. Solid cells show completed
traces, shaded cells show the estimated active traces, and blank cells show
pending work. The estimate is capped by the number of solver workers and the
number of unconsumed traces. A bidirectional run counts two traces per launch
surface. Batch and redirected runs print a line with the count and elapsed time
at roughly 10% completion intervals and at 100%.

For the example, the stage is `output/HIDRA/standard/magnetic/EXAMPLE_BFIELD/`. Its products are

| Path inside the magnetic stage | Contents |
| --- | --- |
| `data/poincare_0000.npy`, `data/poincare_0001.npy`, … | One float64 array per computational toroidal plane. |
| `data/poincare_phi_deg.npy` | Angle for each zero-based file index, in degrees. |
| `data/poincare_forward_counts.npy` | Double-line runs only. An `int64` array of shape `(NLINES, NPLANES)` indexed by launch row and zero-based plane index. |
| `data/toroidal_turns.npy` | Float64 vector `(NLINES,)` in turns, including partial turns at the wall. |
| `plots/poincare/poincare_0000.png`, … | Poloidal section for the corresponding data file. |
| `plots/toroidalTurns.png` | Toroidal turns versus launch radius, with the detected LCFS marked. |
| `logs/poincare.log` | Human-readable run record with field and solver settings, timings, integration and wall-event counts, LCFS, and output locations. Failures include a traceback. |
| `manifest.json` | Authoritative record of the resolved configuration, completion state and published results. |

Index `i` represents `360 * (i + 1) / NPLANES` degrees. The last index is
360°, the periodic image of 0°. For four planes, index 0 is 90° and index 3
is 360°. Each array has shape `(NLINES, 2, max_hits_on_this_plane)`. Channel
0 is poloidal angle in radians and channel 1 is minor radius in metres. Row
indices follow launch order from `START_RADIUS` inward to `END_RADIUS`.
The diagnostic vector uses the same launch order. Reconstruct the
launch radii exactly with `illiad.poincare_solver.launch_seeds(manifest["configuration"]["SAMPLING"])[:, 0]`.
The manifest names the vector in `results.TOROIDAL_TURNS_FILE` and
records `results.TOROIDAL_DIRECTION`, the verified sign
of the forward change in computational angle (+1 clockwise, −1 counterclockwise).
Straight-angle reconstruction uses this sign for every launch.
Each row starts with chronological forward hits, followed by chronological
reverse hits when enabled. Both channels use trailing NaNs up to the largest
row count on that plane. A surface with zero hits has an empty or all-NaN row.
For double-line runs, `results.FORWARD_COUNTS_FILE` names the companion array
relative to `data/`. Its entry `k` is the number of forward hits, so the
reverse hits start at offset `k` and end before the trailing padding.

```python
from illiad.manifest import read_manifest
from illiad.poincare_io import load_plane, load_plane_coordinates

magnetic = resolved.paths  # Paths for a magnetic configuration
results = read_manifest(magnetic)["results"]
angles = load_plane_coordinates(magnetic.data)
section = load_plane(magnetic.data, len(angles) - 1, mmap_mode="r")
theta, radius = section[results["DETECTED_LCFS_INDEX"]]
```

`AVAILABLE_SURFACE_INDICES` lists every seed that completed the prescribed
turn count in every requested direction. A terminal wall event
takes precedence even at that endpoint. Full integration is an operational
proxy for confinement. Independent evidence is needed to establish magnetic
surface closure.

`DETECTED_LCFS_INDEX` follows the existing inner-LCFS launch-order rule.
It is one index inward from the innermost wall-terminated seed. When all
launches complete, the procedure selects index 1. If every launch terminates
at the wall, or the innermost launch terminates there, the workflow reports an
unresolved LCFS and leaves the manifest incomplete. A numerical solver failure
in any direction fails the entire stage.

`results.NPLANES` records the number of planes written. `results.PHI_DEG_FILE` is
the coordinate filename relative to `data/`. Flux can inherit the detected
index or select another available launch index. For a reconstruction count
`M` dividing the magnetic count `N`, reconstruction plane `j` reads magnetic
file index `(j + 1) * (N // M) - 1`. The Fourier fitter consumes the ordered
crossings on the selected planes.

Malformed configuration and missing or incompatible basis files fail preflight
before stage creation. An existing target requires an explicit `--rerun` and
must pass the [rerun checks](#reruns-and-writer-claims). Solver, write and plotting
errors after stage creation leave `complete: false`.
Readers should require the completed manifest before opening numerical files.

### Flux profile

| Section | Writable fields and defaults |
| --- | --- |
| `FLUX` | `PRODUCT="fields"` resolves reconstruction, the scalar grid and the electric gradient. Set `PRODUCT="reconstruction"` for the surface products alone. `LCFS_INDEX=null` (the default) uses `results.DETECTED_LCFS_INDEX` from the completed magnetic manifest. An explicit integer selects an available surface. `NPHI=20`, `NTHETA=180`, `MAX_SUBSETS=4`, `FOURIER_MODES=24`, `FOURIER_REGULARIZATION=1e-6`, `FOURIER_MAX_GAP_DEG=90`, `INTEGRATE_EPSABS=0.005`, `INTEGRATE_EPSREL=0.005`, `PLOT_ALL=true`, `BIG_MESH=true`. |
| `FLUX` straight angle | `STRAIGHT_ANGLE=true`, `PLOT_STRAIGHT_ANGLE=true`, `SL_NTHETA=64`, `SL_MODES=8`, `SL_REGULARIZATION=1e-8`, `SL_MAX_REL_ERROR=0.03`. Set `STRAIGHT_ANGLE=false` and omit the plot flag (or set it to false) to disable both products. Set only `PLOT_STRAIGHT_ANGLE=false` to retain coordinates without their plots. An explicit `PLOT_STRAIGHT_ANGLE=true` enables reconstruction. |
| `INTERPOLATION` grid | `NPHI=360` supplies the full-torus scalar and gradient grid. Radial and poloidal dimensions come from the loaded magnetic mesh. Periodic gradient differences need at least three angles. |
| `INTERPOLATION` profile | `MODE="3d"` (also `"2d"`), `ALPHA=1.0`, `GUESS_PHI_INDEX=-1` (select the highest-ranked reconstruction plane by summed inward flux), `INV_SURF_INDICES=[]`, `DEBUG=false` (set true to log the saved profile diagnostic path). |
| `INTERPOLATION` RBF | `RBF_KERNEL="multiquadric"`, `RBF_NEIGHBORS=48` (null uses all points), `RBF_SMOOTHING=0.001`, `RBF_EPSILON=100.0`, `RBF_QUERY_BATCH_SIZE=512`. Other supported kernels are linear, thin_plate_spline, cubic, quintic, inverse_multiquadric, inverse_quadratic and gaussian. |
| `INTERPOLATION` 3-D fit only | `RBF_PHI_HALF_WINDOW=2`, `RBF_PHI_SCALE=0.72` m per radian, `RBF_POINTS_PER_SURFACE_PER_PHI=180`. The full window must fit the available magnetic source planes. |
| `GRADIENT` | `FILTER_OUTSIDE_LCFS=true`. When enabled, `FILTER_BUFFER_M` defaults to 0.005 m. Optional `INPUT_FIELD_FILE` supplies an existing scalar array for the gradient and skips the fit. Only the interpolation grid count applies in that case. `INPUT_FIELD_UNITS` accepts `"normalized"` (default) or `"volts"` for a supplied potential. |

Both products record `FLUX.SURFACE_FIT="fourier"` in the effective configuration.
For an older v2 input, remove `FLUX.SPLINE_SMOOTHING`. Its FITPACK residual
budget has no numerical conversion to Fourier regularization.
`INTERPOLATION.RBF_SMOOTHING` controls the later scalar-grid fit.

`FLUX.NTHETA` samples each fitted surface. `FLUX.PHI_DEG` lists the
reconstruction planes, and `INTERPOLATION.PHI_DEG` lists the scalar and
electric-field target planes. Reconstruction and transport emitters select
discrete Poincaré planes, so their counts must divide the magnetic plane count.
Source and target angles use clockwise computational degrees from one plane
spacing through 360° inclusive. Fitted profiles require Poincaré data at every
target angle. The stage prefers the actual plane and accepts an exact
magnetic-period image when the effective error vector has no horizontal component. For
example, 360 magnetic planes support 20 full reconstructions and 360 target
planes. Supplied potentials retain their independent target grid.
Reconstruction-only inputs omit both interpolation and gradient sections.

#### Closed-surface reconstruction

On each plane, the Cartesian mean of the innermost launch's finite crossings
in the $(R-R_0,Z)$ plane estimates the magnetic axis. This launch must supply
a single axis reference. A detected island chain there fails the stage. Each ordinary contour
uses this origin. The local angle $\theta$ increases counterclockwise from
positive $R-R_0$. The radius in metres is

$$
r(\theta) = a_0 + \sum_{m=1}^M [a_m \cos(m\theta) + b_m \sin(m\theta)].
$$

The coefficient vector contains the mean term followed by alternating cosine
and sine amplitudes, all in metres. The fit averages exact duplicate angles
modulo $2\pi$. Each distinct angle receives half of each adjacent angular gap
as its weight, normalized over a full turn. Weighted least squares includes
the penalty $\lambda \sum_m m^4(a_m^2+b_m^2)$, where
$\lambda$ is `FOURIER_REGULARIZATION`. Zero disables the penalty.
`FOURIER_MODES` caps $M$ for each loop. The fit uses at most
$(n-1)/2$ harmonics for $n$ distinct angles and halves the order if the
weighted design is ill-conditioned. The log records reductions. At least three
distinct angles, adequate coverage including across the seam
(`FOURIER_MAX_GAP_DEG`), and a positive local radius are required.

For double-line parents, both flux products use the saved forward count to
join the reverse hits in reverse order to the forward hits. When the seed lies
exactly on a crossing plane, the detector excludes its initial point in both
directions. Between two populated legs the calculator counts that seed once
for winding and lobe stride. Only measured crossings enter centroids and fits.
The LCFS-only fit on each target plane uses the counts for its source plane.

For an island chain, the calculator estimates the winding from chronologically
ordered crossings about the magnetic axis. A match to a low-order rational
$p/q$ supplies a candidate lobe count. Striding by $q$ must give localized
groups, each spanning less than a half-turn about the magnetic axis.
For each $q$, the surface with the smallest mean lobe radius supplies
the reference lobe centroids. The calculator matches the other groups to
these centers by minimum total Cartesian distance, then fits each lobe about
its matched center. Saved centers and points retain chronological lobe order.

The quadrature evaluates the same fitted contour as the output mesh. For
local radius $s$, it integrates $B_\phi\,s\,ds\,d\theta$ from $s=0$ to
$r(\theta)$ over a full turn. It translates each quadrature point to
geometric-axis mesh coordinates before interpolating the Cartesian field.
For clockwise computational $\phi$, $B_\phi=-B_x\sin\phi-B_y\cos\phi$.
A split surface encloses the sum of its lobe fluxes. The fitted profile applies
alpha after interpolation of the normalized flux grid.

The model requires one radius per local angle. Uneven or sparse crossings can
bias the centroid or leave too little angular coverage. Near-rational winding
and missed crossings can make the lobe assignment ambiguous. The fit and
sampled LCFS containment checks cannot establish global nestedness or locate
an island O-point. Lobes must represent distinct, disjoint loops for their
flux sum to be meaningful. Folds, stochastic bands, separatrix fitting, domain
stitching, and straight-field-line angles are outside this representation.

#### Profile products

Run `illiad flux-profile input_files/v2_flux_profile.example.json`.
Products live in `output/<MACHINE>/<BASIS>/magnetic/<BFIELD>/profiles/<PROFILE>/data/`. The stage writes
figures in `plots/`, run details in `logs/flux_profile.log`, and publishes one
completed manifest after all requested calculations and writes succeed.
When stdout and stderr are terminals, sequential progress bars count
completed reconstruction and interpolation planes. If either stream is
redirected, newline-delimited updates report elapsed time at roughly 10%
intervals and at completion. Normalization, scalar preparation, electric-field
calculation, saving and optional field plotting use timed status messages.
Routine progress is independent of `INTERPOLATION.DEBUG`.
`FLUX.PLOT_ALL` enables the per-plane reconstruction diagnostics and, for
`PRODUCT="fields"`, the per-plane field diagnostics. The flux-by-surface
figure is always saved. The selected-profile figure is saved when fitting a
profile from reconstructed flux. It shows clipped outward flux labels on the
chosen reconstruction plane and identifies the surface indices eligible for
sample selection. Field panels close the poloidal seam for display. Potential
and field units are V and V/m for a supplied voltage and dimensionless and
m⁻¹ for a normalized potential.

```text
plots/
    flux_by_surface.png
    selected_flux_profile.png
    reconstruction/
        splines_0000.png
        ...
    fields/
        fields_0000.png
        ...
```

The diagnostic subdirectories are created only when their figures are generated.

| File | Quantity and axis order |
| --- | --- |
| `toroidal_flux.npy` | Enclosed toroidal flux Φ in Wb, summed over fitted subsets, indexed by (launch surface, reconstruction plane). The established normalization fills exterior rows with the selected LCFS value and clips each column to [0, ΦLCFS]. |
| `psi_norm.npy` | Dimensionless Ψnorm = Φ / ΦLCFS on the same grid. The denominator is local to the selected plane and must be positive. Launch rows run from outside inward. The LCFS and exterior have value 1. |
| `valid_surfaces.npy`, `reconstruction_phi_deg.npy` | Boolean fit validity in the same surface order, and the actual saved magnetic angles for the selected planes. Exterior rows are invalid. A failed lobe invalidates the full row on that plane and gives NaN flux. A collapsed magnetic-axis launch has zero flux and a false mask. A failed selected LCFS prevents completion. |
| `centers.npy`, `smallest_island_index.npy` | Centers in (surface, plane, subset, [theta radians, minor radius m]) order. The first center of the final launch row is the axis used by interpolation. The per-plane island reference index falls back to the final row on planes without islands. |
| `surface_points.npy` or `lcfs_points.npy` | Fitted coordinates (surface, plane, point, [theta, r]) with `BIG_MESH=true`. Otherwise only the LCFS (plane, point, [theta, r]) is saved. Subset samples are consecutive. Unused slots and invalid surface meshes are NaN. |
| `psi_norm_grid.npy`, `profile.npy` | Fitted fields mode adds the unshaped grid and ψ = 1 − Ψnorm^ALPHA. Both are float64 (target phi, theta, radius). |
| `supplied_potential.npy` | With `GRADIENT.INPUT_FIELD_FILE`, the supplied real scalar replaces the RBF and shaping steps. The stage saves its float64 values and records the units. |
| `electric_xyz.npy` | Both field methods write the Cartesian negative gradient in float64 (X/Y/Z component, radius, theta, target phi) order. |

The interpolator preserves the historical profile ranking by summed inward
flux (1 − Ψnorm), the selected plane's validity mask, and an explicit magnetic
axis sample (Ψnorm = 0). In 2-D mode, off-plane targets linearly blend the
bracketing poloidal RBF fits, including across the seam. In 3-D mode a
wrapped magnetic-plane window is centered on the nearest source and the RBF
is evaluated at the actual target angle. At the geometric axis, the
interpolator retains the poloidal mean of the repaired first radial shell.
Radial nodes include zero and the vessel radius. Poloidal nodes start at
one spacing and end at 2π.

After RBF interpolation and axis regularization, each target plane uses its
innermost launch to center a Fourier fit of the selected single-lobe LCFS.
The saved grid retains interior RBF values, including overshoots. On and
outside the fitted contour it contains exactly 1, giving a shaped profile of
zero for every positive alpha. Fractional alpha still requires nonnegative
interior flux. The gradient is taken from this shaped profile, so a stencil
crossing the LCFS can produce a nonzero field immediately outside it.
The optional gradient filter zeros the field beyond the nearest magnetic
plane's LCFS crossings plus the configured radial buffer.

For an alpha scan, reuse a completed fitted grid directly in Python:

```python
import numpy as np
from illiad.flux import shape_profile
from illiad.manifest import read_manifest

result = read_manifest(profile_paths)["results"]
raw = np.load(profile_paths.data / result["NORMALIZED_GRID_FILE"])
psi = shape_profile(raw, alpha=2.0)
```

For the normal profile, physical potential is V = V₀ψ. The saved vector
is −∇ψ in m⁻¹. Transport scales it by the signed plasma potential V₀ in
volts, and scales the normalized density shape ψ by its own density
amplitude. The two references are `FIELD_FILE_ELECTRIC` and
`FIELD_FILE_DENSITY` in the results. A supplied normalized potential follows
the same voltage convention. A supplied potential in volts produces V/m
directly. Boris rejects this physical field. A separate normalized external
field can be supplied for transport. A supplied potential produces
no density reference. Transport with ion-ion collisions then needs an
explicit density field.

### Ion transport

```bash
illiad boris input_files/v2_ion_transport.example.json
```

With `SAMPLING.LAUNCH_SURFACE_INDEX` omitted or set to `null`, emitters use the
completed profile's `results.SELECTED_LCFS_INDEX`. An explicit value selects a
zero-based original Poincaré surface index from the magnetic stage's
`results.AVAILABLE_SURFACE_INDICES`. Runs can change launch geometry while
reusing the same flux normalization and electric field. On each requested
magnetic plane, transport centers the selected crossings on the midpoint of
their horizontal and vertical extents in the poloidal plane. It fits the local
radius with the flux Fourier fitter and the completed profile's mode ceiling,
regularization and angular gap limit. Each row must sample a single star-shaped
loop about this center. Transport does not separate island lobes.

Emitters sample uniform local angles. Each signed `DELTRS` value adds
`DELTRS * sqrt(1 + (dr/dθ)²)` to the fitted local radius, with radius in
metres and angle in radians. This historical scaling moves emitters along local
rays. After translation back to the geometric axis, the geometric minor radius
is capped at the vessel radius. Cartesian positions use clockwise toroidal
angles. Emitter order is plane, shell, then angle, with contiguous particle
copies. Maxwellian speeds and cosine-weighted hemispherical directions use the
signed local electric-field direction. At zero or invalid field the analytical
Fourier tangent supplies the outward unit normal in the poloidal plane.

| Section | Writable fields and defaults |
| --- | --- |
| `ION` | `SPECIES="Li"`, `CHARGE_NUM=1`, `INITIAL_TEMP_EV=2.0` eV. Optional `MASS_AMU` overrides the mass table. |
| `PLASMA` species | `BACKGROUND_GAS_SPECIES="He"`, `BACKGROUND_ION_CHARGE_NUM=1`. Optional `BACKGROUND_MASS_AMU` overrides the shared neutral and ion mass. |
| `PLASMA` collisions | `BACKGROUND_ION_TEMP_EV=2.0` eV, `ELECTRON_DENSITY=3e18` m⁻³, `NEUTRAL_GAS_TEMP_EV=0.025` eV, `NEUTRAL_GAS_DENSITY=3e17` m⁻³. |
| `PLASMA` potential | `PLASMA_POTENTIAL=25.0` V for singly charged backgrounds. To calculate the potential, omit it and supply `ELECTRON_TEMP_EV` (calculation default 50.0 eV), `ION_ELECTRON_SAT_CURRENT_RATIO` (calculation default 0.5), or both. |
| `PLASMA` fields | Optional `FIELD_FILE_ELECTRIC` and `FIELD_FILE_DENSITY` explicitly replace the corresponding profile products. Electric input is required for the field and emitter normals. Ion-ion collisions require a density file. |
| `COLLISIONS` | Both operators default to JSON `null` (disabled). Set `ION_NEUTRAL` to `"langevin"` and `ION_ION` to `"fokker_planck"` to enable them independently. |
| `INTEGRATION` | `DT=1e-8` s and `TMAX=0.001` s. |
| `SAMPLING` | `LAUNCH_SURFACE_INDEX=null`, `NPHI=120`, `NTHETA=60`, `NPARTICLES_PER_EMITTER=10`, `DELTRS=[0.0]` (signed shell offsets in metres). |
| `TRACKING` | `NPHI=60`, `NTHETA=30`, `NPARTICLES_PER_EMITTER=1`, `STRIDE=15` integration updates. When reducing the emitter grid, select tracking counts that fit it. |
| `PLANE_CROSSINGS` | `PHI_DEG=[]` disables the diagnostic. With angles supplied, the default histogram has `NR=191` radial bins, `NTHETA=180` poloidal bins and `TIME_BINS=100` time bins. |

The run models one test species and one background species, each with a fixed
positive integer ion charge state. The effective configuration records the
element or isotope identifiers and the resolved masses in amu. For example,
`Li` is 6.941 amu, `Li-7` is 7.016004 amu, and `He` and `He-4` are
both 4.002603 amu. The source is
`illiad.utilities.physical_constants.SPECIES_MASS_AMU`.

When requested, the calculated voltage for a singly charged background is
`0.5 × T_e × ln[m_gas / (2π × m_e × current_ratio)]`, with electron temperature
in eV and both masses in kg. A background charge state above one requires
explicit `PLASMA_POTENTIAL`, including when collisions are disabled.
The manifest records the potential prescription as `input` for the fixed
voltage (including the default) or `calculated` for the temperature-based formula.

`INITIAL_TEMP_EV` sets the launch speed distribution.
`BACKGROUND_ION_TEMP_EV` sets the Coulomb bath temperature.
`NEUTRAL_GAS_TEMP_EV` sets the Langevin bath variance. Default-valued density
scales and bath temperatures may be written explicitly for disabled collision
families. They are omitted from the effective configuration. Nondefault values
for disabled collision families raise a configuration error.

Emitters occupy every requested toroidal launch plane, shell and poloidal
angle. The poloidal samples are at `360*j/NTHETA` degrees starting at zero.
The effective settings include launch angles, emitter count and particle count.
Tracking uses the first shell. For each of the phi, theta and particle-copy
axes, it selects rounded, evenly spaced indices from zero to the last
available index (a single selection uses zero). The effective tracking section
records the selected toroidal angles and number of tracked particles.

Boris performs up to `int(TMAX // DT)` updates. The resolver records that bound
as `MAX_UPDATES` and includes the initial state in `MAX_TIME_LEVELS`. Trace
output saves the initial state, every stride and the final position once.
`TRACKING.MAX_SAVED_LEVELS` bounds the trace length. Early wall termination
determines the actual final update and saved times. With the CLI defaults,
floating-point floor division gives 99,999 updates and 100,000 time levels.

#### Field compatibility and scaling

The fitted profile is ψ = 1 − Ψnorm^α. The consumed electric array must be
Eₙ = −∇ψ (1/m), stored as `(XYZ component, radius, theta, phi)`. The physical
field is E = V₀ Eₙ. The same signed multiplier applies to either potential
prescription. A negative V₀ reverses both the electric force on a positive
ion and the launch direction wherever E is nonzero. The manifest records
`POTENTIAL_SOURCE`, `ELECTRIC_FIELD_UNITS` and `ELECTRIC_FIELD_MULTIPLIER_V`.

Boris reuses magnetic interpolation weights. The inherited geometry fixes the
major radius and minor radial extent. Radius includes both zero and the vessel
edge. Poloidal nodes run from one angular increment through 2π. The magnetic
basis spans one of five toroidal sectors. A plasma field spans all five, with
computational phi increasing clockwise from one increment through 360°.
Its `nr` and `ntheta` must equal the magnetic counts and its toroidal count
must equal five times the basis `nphi`. For a profile field, set
`INTERPOLATION.NPHI` accordingly when generating the profile. The independent
Poincaré plane count controls which toroidal angles are available for launch.

A bare external electric NPY supplied via `PLASMA.FIELD_FILE_ELECTRIC` declares
these same coordinates, units and Cartesian components. A density override
declares a normalized scalar on the same nodes in `(phi, theta, radius)` order.
The workflow checks the inherited geometry, published angular grid and array
dimensions. Bare NPY files carry no metadata to verify their physical units,
origin or angular orientation. Supply normalized fields prepared on this grid.
For a trace test-ion population in a quasineutral plasma with one background
ion species, `n_e = Z_b n_b`. The loader multiplies the normalized shape by
`ELECTRON_DENSITY / BACKGROUND_ION_CHARGE_NUM` once and clamps negative density
nodes to zero. The mesh and the direct `Boris.integrate(ion_density=...)` scalar
both represent background ion number density in m⁻³. The density array is
loaded only for Fokker–Planck.

#### Collision coefficients

Langevin uses the incoming ion speed relative to the stationary gas, background
neutral velocity variance `k_B T_g / m_g`, and a constant momentum-transfer
cross-section of 10⁻¹⁹ m². This approximate stochastic relaxation omits
species-pair and energy dependence of the cross-section and does not in general
thermalize the test ions to a Maxwellian.

The Coulomb bath is Maxwellian. The transport workflow uses a stationary bath
and a fixed Coulomb logarithm of 10, a weak-coupling approximation whose
accuracy depends on plasma conditions and species. With relative speed `r`,
bath thermal speed `v_b = sqrt(2 k_B T_b / m_b)`, and `x = (r/v_b)^2`,
let `C = n_b (Z_a Z_b e²)² lnΛ / (4π ε₀² m_a²)`. The update evaluates
`F(x) = ψ(x)/x^(3/2)` using its cubic series near zero.
It computes the drag frequency `C (1 + m_a/m_b) F/v_b³`,
parallel variance rate `C F/v_b`, and transverse variance rate per component
`C [(x - 1/2) F + (2/√π) exp(-x)]/v_b`. These are increment variance rates
in (m/s)² per second. The diffusion tensor in the forward equation is half
the covariance rate when the differential operator carries no separate
factor of one-half. At zero relative speed both rates reduce to
`4 C / (3 √π v_b)` and there is no drag increment.

For v2 transport inputs, use `MASS_AMU`, `INITIAL_TEMP_EV`, and
`ELECTRON_DENSITY` in place of the former `ION_MASS`, `ION_TEMP`, and
`PLASMA_DENSITY` keys. To reproduce the original input with a singly charged
background, carry over the previous density amplitude and set both the launch
and ion bath temperatures to the previous `ION_TEMP` when Coulomb is enabled.
Historical manifests retain their original configuration fields and units.

#### Products and timing

The run lives under `profiles/<PROFILE>/transport/<RUN>/`. Its manifest results
and `logs/boris.log` record both the profile's `SELECTED_LCFS_INDEX` and the
effective `LAUNCH_SURFACE_INDEX`. The log also records settings, timings,
device, counts and diagnostic output. Warp uses
CUDA when available, otherwise CPU. The same float64 pusher runs on both.
Memory for saved positions and velocities scales with the tracked particle
count and the saved time levels. Large production runs can exceed device memory.

| File in `data/` | Meaning |
| --- | --- |
| `initVelPos.npy` | One row per launched ion, XYZ velocity (m/s) followed by XYZ position (m). Particle IDs in all products are zero-based row indices. |
| `Ion_traces.npy`, `Ion_velocities.npy` | XYZ positions and velocities, shaped (saved level, tracked ID, 3). Samples after an individual impact repeat its terminal state while other particles continue. |
| `trace_sampling.npz` | `particle_ids`, integer `steps`, `time_s` for positions and `velocity_time_s` for the leapfrog velocities. Both start at launch. Each subsequent position at k·dt advances with the stored velocity at (k−½)·dt, which includes that step's collisions. |
| `Wallpt_OUTPUT.npy` | Seven rows per set of hits, ordered by launch ID. Rows are minor radius, poloidal and computational toroidal angles (m, rad, rad), Cartesian velocity (m/s), and the legacy last-inside update index. A hit is the first sampled position at or beyond the vessel. |
| `impacts.npz` | Aligned `particle_ids`, first outside `impact_step`, `energy_eV`, `normal_angle_deg` and `toroidal_angle_deg`. |
| `deposition.npz` | Raw impact `counts[theta, phi]` with explicit degree bin edges. The historical wall histogram uses (198° − computational phi) modulo 360°, 1° toroidal bins and 2° poloidal bins. The combined impact maps use (18° − computational phi) modulo 360°. |
| `residence.npz` | Per-particle `end_time_s` at impact or last observation, and `time_s`, `active_count` at each update. Survivors are right-censored. The manifest includes the trapezoidal integral of the observed survival fraction and the separate historical exponential tail correction when the final fraction is positive and declining. |

Startup applies the electromagnetic Boris push over −DT/2 to establish the
staggered velocity. Each update samples the fields and ion density, if used,
at the starting position. The velocity push applies an electric half-kick,
a magnetic half-rotation, a full DT of Langevin collisions if enabled, a full
DT of Fokker–Planck collisions if enabled, the second magnetic half-rotation,
and the second electric half-kick. Position then advances with the resulting
velocity. With both collisions disabled the two magnetic half-rotations
reduce to one full rotation. The sequence follows the mid-velocity-push method
of [Vay et al. (2025)](https://doi.org/10.1103/PhysRevE.111.025306), with
prescribed-background collision operators in place of their PIC collision step.

Gyrofrequency correction uses the tangent of half the physical gyrophase
for the signed rotation duration. For a half-rotation this is a quarter of
the full-step gyrophase. The rotation is the identity at zero magnetic field.
The old tangent formulation had no pole guard, and the corrected rotation
still requires timesteps well below the first full-rotation pole at
`|q| |B| DT / m = π`. Choose DT so that this gyrophase and the relevant
collision rate times DT are small throughout the run. Correcting gyrophase
in a locally frozen field still leaves error in the position advance and
in spatially varying fields.

Wall crossings are resolved to an update. The impact velocity is the same
stored velocity used to advance to the first outside sample. Empty impact
products retain their usual dimensions.
The survival figure uses the full population and reports the restricted
integral and any extrapolated tail contribution. The trajectory figure uses
saved particle IDs and steps, with a lost particle's path ending at its first
stored terminal sample. The final saved sample remains valid for survivors.
Both figures are saved directly in `plots/` when their respective products
are available. The wall histogram is available for empty runs. Its
nonempty color values are probability densities per square degree.
The angle and energy maps require at least one hit. Their scatter points
represent individual impacts, and their marginals count impacts in the
labeled range. Toroidal incidence is the angle to the positive toroidal
unit vector, from 0° to 180°.

#### HIDRA plotting coordinates

Computational phi increases clockwise. The stated HIDRA reference places
computational zero 18° clockwise from the south-side split. The historical
display formulas use computational phi in degrees and wrap modulo 360°.
The histogram uses `198° − phi`, the scatter maps use `18° − phi`, and the
Poincaré annotation uses `phi + 198°`. The histogram assigns exactly +180°
to the last poloidal bin. The impact maps wrap that seam to −180°.
`PHI_OFFSET_DEG` rotates coil filaments before magnetic field calculation.
Coil offsets and the display origins are independent.

Static deposition overlays read `input_files/HIDRA_ports.csv` when
available at invocation. They first map CSV toroidal angles to computational
phi with `(162° − phi_csv) mod 360°`, as does the 3D viewer.
Each plot then applies its own historical display transform to both the
ports and the impacts. The RLP at CSV 216° maps to computational 306°,
histogram 252°, and scatter 72°. HIDRA-MAT at CSV 72° maps to computational
90°, histogram 108°, and scatter 288°. Their physical positions are 36°
and 252° counterclockwise from the south split, respectively. Both are at
the outboard poloidal midplane, consistent with the CSV convention of
zero outboard and positive angles toward the top of the vessel.
See [Gula et al., Fig. 1](https://doi.org/10.1088/1741-4326/aea4c5).
Port outlines retain the historical elliptical approximation. Their full
angular widths and heights use the arcsine of diameter divided by the CSV
major and minor radii, respectively. Outlines that cross a display seam
are drawn on both sides.

```text
plots/
    IonTraces.png
    IonsVtime.png
    launch/
        E0_Dist.png
        V0_Dist.png
        launch_plane_0000.png
        ...
    deposition/
        Wall_Histogram.png
        WallPts_AngleCombined.png
        WallPts_EnergyCombined.png
        WallPts_PHIAngleCombined.png
```

#### Interactive trajectory playback and export

The [trajectory viewer](PUBLIC_API.md#trajectory-visualization) reads a
completed transport manifest and resolves its references relative to the
stage's `data/` directory. It maps original particle IDs to the saved
position and velocity columns and uses the saved steps and timestamps.
An active marker disappears at the first saved step greater than or equal
to its impact step. The connected history includes the first stored
terminal point and excludes the repeated terminal samples that follow.
Survivors remain visible through the final saved level. Retained terminal
states originate at the first outside integration update even when they
first appear on a later saved level.

The wireframe and optional port outlines use laboratory Cartesian metres
with the resolved geometry and computational toroidal angles. The 3D
ports use the CSV conversion directly. Static plot display transforms
and coil offsets do not enter the 3D geometry. Explicit PNG and MP4
exports are separate from the stage publication.

### Ancestor handoffs and validation

| Producer | Contract for consumers |
| --- | --- |
| Completed fieldsolver | Supply HIDRA geometry, mesh, named coil products and signed reference currents as described in [basis metadata](#basis-metadata). |
| Completed magnetic stage | Supply the effective `ANALYSIS`, `MAGNETIC`, `GEOMETRY` and `SAMPLING` metadata and `results.TOROIDAL_DIRECTION` (+1 or −1). Publish `results.DETECTED_LCFS_INDEX` and `results.AVAILABLE_SURFACE_INDICES` as zero-based integer indices into the saved surfaces. The list contains distinct candidates below `NLINES` and includes the detection. |
| Completed profile | Record the effective `FLUX.LCFS_INDEX` and publish the same index as `results.SELECTED_LCFS_INDEX`. For a field-producing profile, record `INTERPOLATION.NPHI` and its `PHI_DEG` coordinates. Publish the available `results.FIELD_FILE_ELECTRIC` and `results.FIELD_FILE_DENSITY` as filenames relative to the profile's `data/`. |

Flux copies magnetic settings and geometry. It can select any surface the
magnetic result lists. Transport copies magnetic settings from the magnetic
ancestor, checks the profile's copy for conflicts, and takes the profile LCFS,
field grid and applicable field references from the profile. The input schemas
reject attempts to set these inherited quantities in a child. Reconstruction
resolution, RBF parameters, Poincaré integration controls and emitter/trace
resolutions never propagate implicitly. A reconstruction-only
profile supplies the default launch surface. Transport then requires explicit external
paths for every active field, and the field grids must be verified by the workflow.

Malformed JSON, duplicate keys, unknown fields, unsafe identities, non-finite
numbers, invalid types or ranges and contradictory options raise
`illiad.config.ConfigError`. Errors identify the relevant key or manifest.
Counts require JSON integers. Inheritance checks stage and schema version,
completion, identity, metadata consistency, surface membership, plane
coordinates and file readability. The magnetic stage publishes completion after all
output workers finish and the workflow saves the coordinate array and
toroidal-turn diagnostic. All dependent workflows recheck ancestor manifest
revisions under the setup claim. A failed integration or product
write leaves an incomplete manifest and records the exception in the run log.

To extend the interface, add a field and validator to its consuming stage in
`illiad/_config_schema.py`, identify the numerical argument that consumes it,
and test its effective value. Add an explicit handoff in `illiad/config.py`
when another stage needs it. Keep runtime scientific results in the producer's
manifest. The CLI passes the input path and optional `--rerun` flag to the
same [Python workflows](PUBLIC_API.md#installed-commands).

## Manifests and Completion

Each stage owns one compact `manifest.json`. The stage labels are `fieldsolver`, `magnetic`,
`flux_profile` and `ion_transport`. An initial flux-profile manifest with empty
metadata looks like this.

```json
{
  "schema_version": 3,
  "stage": "flux_profile",
  "complete": false,
  "configuration": {},
  "results": {}
}
```

The caller supplies `configuration` and `results` as JSON objects with string
keys, arrays, strings, finite numbers, booleans and null. The resolver
supplies effective settings, including inherited values, defaults, derived
settings and resolved input paths. Results can include a detected or selected
LCFS index. Numerical arrays belong in `data/`.

A profile runs against its completed magnetic parent:

```python
import illiad
from illiad.config import resolve_config
from illiad.manifest import read_manifest

profile = resolve_config("inputs/flux_LCFS32.json", "flux_profile")
results = illiad.flux_profile(profile)
metadata = read_manifest(profile.paths)
```

`start_stage` checks the target and validates the schema, stage type and completion
of every required ancestor before creating any directories or claims. It repeats
those checks while holding the setup claim, then creates fresh `data/`, `plots/` and
`logs/` directories and publishes `complete: false` before yielding to the
writer. `mark_complete` records the workflow's verified results. A clean exit
then publishes them using a temporary file in the stage directory and atomic
replacement. An exception after marking completion, a failed completion write
or returning without marking completion leaves the manifest incomplete. Failure
during initial publication can leave a directory without a manifest. Readers
reject both states. Use `read_manifest(paths, require_complete=False)` to
inspect an incomplete manifest.

### Reruns and writer claims

An existing target, including an interrupted run, raises `FileExistsError` by
default. A named basis is immutable and fieldsolver has no rerun option.
Use a new `BASIS` for changes to the mesh, coil representation, alignment or
reference currents. For downstream stages, `--rerun` or `rerun=True` moves
an existing leaf directory to a unique archive under `<output_root>/.illiad/<machine>/<basis>/archive-*/`
before creating the replacement. The archive preserves the stage's relative
path and every old file. `attempt.archived_directory` gives its location.
A stage with downstream analyses requires a new stage identifier or output root
so that existing descendants keep their original parent.

Writers use two empty directories as exclusive claims.

- `<output_root>/.illiad/<machine>/<basis>/setup` protects the basis tree during
  ancestor revalidation, archiving, directory creation and initial publication.
  The writer releases it before computation, allowing siblings to run concurrently.
- `<stage>/.writer` protects one stage from reruns through computation and final
  publication. Both claims can be present during setup.

Contenders receive `FileExistsError` and can retry after the owner releases its
claim. These guarantees rely on exclusive directory creation and atomic
same-filesystem rename.

### Recovery after interruption

An abrupt exit can leave either or both claims behind. Pause new launches for
the affected basis tree. Check the job scheduler or process lists on the hosts
sharing the output root and confirm that no active process owns each claim you
intend to remove. Once confirmed, use `rmdir` on each orphaned claim directory.
Keep the surrounding stage and administration directories, which hold products
and archives.

For a failed fieldsolver calculation, prefer a new basis name. To retry the
same name, first stop writers as above, confirm that the basis is incomplete
or lacks a manifest, and move its entire directory aside outside the managed
tree. Never replace a completed basis or reuse individual partial arrays.

If initial publication failed after archiving, the previous manifest and products
are together under `<output_root>/.illiad/<machine>/<basis>/archive-*/<stage-relative-path>/`.
For example, a profile's relative path is `HIDRA/standard/magnetic/IOTA3/profiles/LCFS32/`. This location
also works when setup failed before returning an `attempt`. Identify the intended
archive by its manifest configuration, results and products. To retry the analysis,
leave the archive in place and start the stage with `rerun=True`. To restore the
previous run, first confirm it completed, keep writers stopped, move any partial
target aside, and restore the archived stage directory as a unit to its original
path. This keeps the manifest paired with the products it describes.
