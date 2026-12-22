# Output files and stage dependencies

[JSON inputs and arguments](INPUTS.md) · [Numerical methods](NUMERICS.md) ·
[Python API](PUBLIC_API.md) · [Reruns](#reruns-and-writer-claims) ·
[Recovery](#recovery-after-interruption)

Each calculation writes a named directory. Start with its `manifest.json`.
Check `"complete": true`, read the effective inputs in `configuration` and
use `results` to find the numerical files under `data/`.

| Looking for | Where to start |
| --- | --- |
| Coil fields and current normalization | [Basis](#magnetic-basis-generation) |
| Poincaré planes, turn counts and the LCFS | [Magnetic analysis](#magnetic-analysis) |
| Flux, straight-line angles or −∇ψ | [Flux profile](#flux-profile) |
| Wall impacts, residence times or trajectories | [Transport products](#products-and-timing) |
| Directional particle counts and energy | [Plane crossings](#particle-plane-crossings) |
| Which calculation to repeat | [Parameter scans](#parameter-scans) |

## Stage directories

The [four example commands](../README.md#analysis-workflow) produce this
hierarchy. The separate smoke test stops at `output/HIDRA/smoke/`.

```text
output/HIDRA/
└── standard/                         BASIS
    ├── manifest.json
    ├── data/                         tor.npy, hel.npy, vert.npy
    ├── logs/
    ├── plots/
    └── magnetic/
        └── EXAMPLE_BFIELD/           BFIELD
            └── profiles/
                └── EXAMPLE_PROFILE/  PROFILE
                    └── transport/
                        └── typ-001/  RUN
```

Each named stage has its own `manifest.json`, `data/`, `logs/` and `plots/`.
The tree shows these only for the basis. Some plot directories can be empty.
To relocate a tree, move it as a unit and set `ANALYSIS.OUTPUT_ROOT` in
each input. Keep external data accessible at their recorded paths.

### Read a completed run

From the repository root after running the example, check the total number
of impacts against the raw deposition bins.

```python
import numpy as np

from illiad.manifest import read_manifest
from illiad.stages import StagePaths

run = StagePaths("HIDRA", "standard", "EXAMPLE_BFIELD", "EXAMPLE_PROFILE", "typ-001")
results = read_manifest(run)["results"]
with np.load(run.data / results["DEPOSITION_FILE"]) as wall:
    print(wall["counts"].shape)  # (poloidal bins, toroidal bins)
    print(wall["counts"].sum(), results["N_WALL_IMPACTS"])
```

`StagePaths` accepts `output_root=` for another location. Constructing it
does no I/O. Its `ancestors` property lists the stages from the basis to
the immediate parent. `read_manifest` requires completion by default.

### Parameter scans

Choose a new identifier at the first stage affected by the change. Run that
stage and only the later stages you need. The names are labels. Changing
`RUN` to `Li_Vp80` alone leaves the voltage unchanged.

| What changes | Keep | First new identifier |
| --- | --- | --- |
| Mesh, coils, alignment, reference currents | `MACHINE` | `BASIS` |
| Operating currents, error field, seeds, trace length or plane count | Basis | `BFIELD` |
| LCFS selection, Fourier fit, profile exponent, gradient or interpolation | Magnetic analysis | `PROFILE` |
| Voltage, collision model, ion species, launch surface or tracking | Profile | `RUN` |

For a [voltage scan](INPUTS.md#collisions), one normalized profile can
support several runs. For a mesh study, changing `[191, 180, 360]` to
`[381, 360, 720]` needs a fresh basis. Use 720 magnetic crossing planes
for direct matches on all 720 field planes, then check
[the other plane counts](INPUTS.md#matching-the-grids).

## Nested stage inputs

Each [ANALYSIS](INPUTS.md#analysis) repeats its parent names. The resolver
reads completed parent manifests and checks their identities, versions,
geometry and required files. Schema 3 requires a new tree for older inputs
or outputs. Regenerate it from the [current templates](../input_files/).

| Producer | What the next stage uses |
| --- | --- |
| `fieldsolver` | Fixed geometry, mesh counts, basis filenames and signed reference currents. |
| `magnetic` | Assembled field settings, plane coordinates, forward toroidal direction, available surfaces and detected LCFS. |
| `flux_profile` | Selected LCFS, contour fitting settings, field grid and applicable field references. Straight launches also need accepted coordinates. |

`resolve_config` reads the JSON and ancestor metadata without claiming a
directory. Its `configuration` property returns a fresh dictionary on each
access. Saved magnetic filenames are relative to the basis `data/` directory.
The resolver expands them for numerical callers. A profile field reference
is relative to the profile `data/` directory or an absolute external path.
`OUTPUT_ROOT` belongs to the resolved paths and is omitted from the saved
`ANALYSIS` identifiers. See [checking an input](INPUTS.md#check-a-configuration).

## Magnetic basis generation

[Fieldsolver inputs](INPUTS.md#fieldsolver) · [Field assembly](NUMERICS.md#magnetic-field)

HIDRA has a 0.72 m major radius, a 0.19 m minor radius and five toroidal
field periods. The basis stores one sector. For the production example
each real array has shape `(3, 191, 180, 72)` in Cartesian component,
minor radius, poloidal angle and toroidal angle order. Components are
`(Bx, By, Bz)` in tesla. Nodes span 0–0.19 m, 2°–360° and 1°–72°, respectively.

| Coil label | File in `data/` | Manifest key in `results` |
| --- | --- | --- |
| `toroidal_field` | `tor.npy` | `FIELD_FILE_TOR` |
| `Helix` | `hel.npy` | `FIELD_FILE_HEL` |
| `Vertical_Field_Coil` | `vert.npy` | `FIELD_FILE_VERT` |

Only requested families are written. The example uses +1000 A for each.
Check `logs/fieldsolver.log` for the mesh, device and filament counts.

### Basis metadata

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

### Coil file convention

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

## Magnetic analysis

[Poincaré inputs](INPUTS.md#poincare) · [Tracing method](NUMERICS.md#field-line-tracing)

The effective `MAGNETIC` section records the basis filenames, currents,
numeric unsigned gains, polarities, `REFERENCE_CURRENT_A_{TOR,HEL,VERT}` for
the supplied bases, signed `MULTIPLIER_{TOR,HEL,VERT}`, the effective
`ERROR_FIELD_XYZ_T`, and `STORED_MESH_COUNTS` in `(r, theta, phi)` order.
Subsequent stages check this snapshot against the named basis.

### Querying the assembled field

`illiad.mesh.load_field(resolved.configuration)` takes the effective
geometry and magnetic settings from the resolver and applies the same basis
preflight and assembly as the workflows. It reads the basis files without
creating a stage directory, manifest, or Poincaré products. See the
[public Python example](PUBLIC_API.md#magnetic-field-interrogation).

### Running and reading a magnetic stage

The example writes to `output/HIDRA/standard/magnetic/EXAMPLE_BFIELD/`.
Computational φ increases clockwise from +X viewed from +Z. Use the saved
coordinate array for plane selection. File index zero is the **first angle
after zero**, and the last index is 360°.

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

To read the detected LCFS on the periodic image of 0°, open the last plane
and discard the padding.

```python
import numpy as np

from illiad.manifest import read_manifest
from illiad.poincare_io import load_plane, load_plane_coordinates
from illiad.stages import StagePaths

magnetic = StagePaths("HIDRA", "standard", "EXAMPLE_BFIELD")
results = read_manifest(magnetic)["results"]
angles = load_plane_coordinates(magnetic.data)
section = load_plane(magnetic.data, len(angles) - 1, mmap_mode="r")
theta, radius = section[results["DETECTED_LCFS_INDEX"]]
keep = np.isfinite(theta) & np.isfinite(radius)
theta, radius = theta[keep], radius[keep]
```

Each plane has shape `(NLINES, 2, max_hits_on_this_plane)`. Rows run from
the outermost seed inward. Channel 0 is poloidal angle in radians and
channel 1 is minor radius in metres. For index `i` the toroidal angle is
`360 × (i + 1) / NPLANES` degrees. For four planes the first file is 90°.

Rows contain chronological forward hits, then chronological reverse hits
if requested, then NaN padding. In a double line, `poincare_forward_counts.npy`
gives the split index for each row and plane. The initial seed is omitted.
`TOROIDAL_DIRECTION` records the forward sign (+1 clockwise or −1
counterclockwise). Turn totals include both directions and partial turns
to the wall. Recreate seed radii with
`illiad.poincare_solver.launch_seeds(sampling)[:, 0]` using the saved
`configuration.SAMPLING`.

### Interpreting the LCFS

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

## Flux profile

[Profile inputs](INPUTS.md#flux-profile) · [Grid matching](INPUTS.md#matching-the-grids)

### Closed-surface reconstruction

The stage records `FLUX.SURFACE_FIT="fourier"` and `SELECTED_LCFS_INDEX`.
`FLUX.PHI_DEG` lists reconstruction planes. `INTERPOLATION.PHI_DEG`, when
present, lists the target field planes. The selected contour must fit on
every reconstruction plane and enclose positive finite toroidal flux.
See [contour fitting, islands and quadrature](NUMERICS.md#closed-surface-reconstruction).

### Profile products

In `profiles/<PROFILE>/data/` both products include the first five rows
below. The remaining arrays depend on how the scalar field was obtained.
A supplied potential in volts produces V/m. Boris needs a separate field
in m⁻¹ in that case. Neither supplied-scalar mode produces a density file.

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

The fitted normalized flux is 1 on and outside the LCFS, where the profile is
zero. An interior overshoot can survive the fit. A gradient stencil can
cross the LCFS and give a nonzero field just outside it. At the geometric
axis, the [gradient calculation](NUMERICS.md#geometric-axis) stores a single
Cartesian value per toroidal plane across all coincident poloidal indices.

To inspect a different exponent using the saved fit in memory, run

```python
import numpy as np

from illiad.flux import shape_profile
from illiad.manifest import read_manifest
from illiad.stages import StagePaths

profile = StagePaths("HIDRA", "standard", "EXAMPLE_BFIELD", "EXAMPLE_PROFILE")
files = read_manifest(profile)["results"]
grid = np.load(profile.data / files["NORMALIZED_GRID_FILE"])
psi = shape_profile(grid, alpha=2.0)
```

This creates a new array in memory. To publish a new profile and its
gradient for transport, change `INTERPOLATION.ALPHA` and `ANALYSIS.PROFILE`
and run `flux-profile` again.

Check `logs/flux_profile.log` and `plots/flux_by_surface.png`. Fitted profiles
also have `plots/selected_flux_profile.png`. Per-plane figures appear in
`plots/reconstruction/` and `plots/fields/` when enabled.

### Straight-angle files

When enabled, `results.STRAIGHT_ANGLE_DIRECTORY` points to
`data/straight_angle/`. Read `diagnostics.json` for accepted, skipped and
rejected charts. `complete_surfaces` lists the surfaces with all lobes
accepted across all reconstruction planes. Each `Coordinates_0000.npz`-style
file corresponds to a reconstruction plane.

| Array | Meaning |
| --- | --- |
| `surface_lobe` | One row per accepted chart, ordered as surface index, multiplicity and lobe index. |
| `theta_sl`, `coordinate_points` | Straight phases in radians and sampled `(R − R₀, Z)` coordinates in m for each chart. |
| `coefficients` | Fourier coefficients for both coordinates, with constant, cosine and sine blocks. |
| `frequency_per_return`, `iota_sl` | Local turns per chart return and signed phase slope per computational toroidal turn. |
| `sample_offsets` | Slice boundaries into `toroidal_turns` and `crossing_theta_sl` for each chart. |

The optional figures are in `plots/straight_angle/`. The checkout also
provides a [3-D wireframe script](../misc_scripts/plot_straight_angle_wireframe_3d.py).

## Ion transport

[Transport inputs](INPUTS.md#boris) · [Boris update](NUMERICS.md#boris-update)

The profile supplies the default launch surface. An explicit
`SAMPLING.LAUNCH_SURFACE_INDEX` changes the emitter geometry while retaining
the profile normalization and fields. The manifest and `logs/boris.log`
record both `SELECTED_LCFS_INDEX` and `LAUNCH_SURFACE_INDEX`.

On each launch plane, the midpoint of the selected crossings' horizontal
and vertical extents defines the local center. The contour must form a
single star-shaped loop. The fit reuses the profile's Fourier mode limit,
regularization and maximum gap. Geometric launches sample uniform local
angles. Straight launches use the corresponding accepted single-loop
chart to redistribute sites on the same contour.

Each signed `DELTRS` entry adds `DELTRS × sqrt(1 + (dr/dθ)²)` along a local
radial ray, with radius in metres and angle in radians. The geometric
minor radius is capped at the vessel wall. Emitters are ordered by plane,
shell and angle, with contiguous particle copies. Speeds are Maxwellian.
Cosine-weighted launch directions follow the signed physical electric
field, with the outward contour normal as fallback.

### Field compatibility and scaling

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

When requested, the calculated voltage for a singly charged background is
`0.5 × T_e × ln[m_gas / (2π × m_e × current_ratio)]`, with electron temperature
in eV and both masses in kg. A background charge state above one requires
explicit `PLASMA_POTENTIAL`, including when collisions are disabled.
The manifest records the potential source as `input` for the fixed
voltage (including the default) or `calculated` for the temperature-based formula.

### Collision coefficients

The Langevin operator uses a stationary neutral gas. Fokker–Planck uses
the local background ion density and a Maxwellian bath. See the
[coefficient definitions and assumptions](NUMERICS.md#collision-coefficients)
and [collision inputs](INPUTS.md#collisions).

### Products and timing

Under `profiles/<PROFILE>/transport/<RUN>/` the full population contributes
to impacts, deposition and residence statistics. Only tracked ions appear
in the trajectory arrays. Tracking selects rounded, evenly spaced indices
on the first shell, with a single selection taking index zero.

| File in `data/` | Meaning |
| --- | --- |
| `initVelPos.npy` | One row per launched ion, XYZ velocity (m/s) followed by XYZ position (m). Particle IDs in all products are zero-based row indices. |
| `Ion_traces.npy`, `Ion_velocities.npy` | XYZ positions and velocities, shaped (saved level, tracked ID, 3). Samples after an individual impact repeat its terminal state while other particles continue. |
| `trace_sampling.npz` | `particle_ids`, integer `steps`, `time_s` for positions and `velocity_time_s` for the leapfrog velocities. Both start at launch. Each subsequent position at k·dt advances with the stored velocity at (k−½)·dt, which includes that step's collisions. |
| `Wallpt_OUTPUT.npy` | Seven rows per set of hits, ordered by launch ID. Rows are minor radius, poloidal and computational toroidal angles (m, rad, rad), Cartesian velocity (m/s), and the legacy last-inside update index. A hit is the first sampled position at or beyond the vessel. |
| `impacts.npz` | Aligned `particle_ids`, first outside `impact_step`, `energy_eV`, `normal_angle_deg` and `toroidal_angle_deg`. |
| `deposition.npz` | Raw impact `counts[theta, phi]` with explicit degree bin edges. The historical wall histogram uses (198° − computational phi) modulo 360°, 1° toroidal bins and 2° poloidal bins. The combined impact maps use (18° − computational phi) modulo 360°. |
| `residence.npz` | Per-particle `end_time_s` at impact or last observation, and `time_s`, `active_count` at each update. Survivors are right-censored. The manifest includes the trapezoidal integral of the observed survival fraction and the separate historical exponential tail correction when the final fraction is positive and declining. |

Use `trace_sampling.npz` to map a tracked column to its original launch ID.
For a wall hit, use the first outside update in `impacts.npz`. The legacy
wall file records the last inside index. Position times and staggered
velocity times differ after launch.

Boris performs up to `int(TMAX // DT)` updates. The resolver records that bound
as `MAX_UPDATES` and includes the initial state in `MAX_TIME_LEVELS`. Trace
output saves the initial state, every stride and the final position once.
`TRACKING.MAX_SAVED_LEVELS` bounds the trace length. Early wall termination
determines the actual final update and saved times. With the CLI defaults,
floating-point floor division gives 99,999 updates and 100,000 time levels.

Check `results.INTEGRATION_UPDATES` and `results.INTEGRATED_TIME_S` for
the actual interval. The manifest reports the observed residence integral
in `RESTRICTED_RESIDENCE_S` and the extrapolation separately in
`RESIDENCE_TAIL_CORRECTION_S`. Keep these separate when comparing runs with
different observation windows.

### Particle plane crossings

When `PLANE_CROSSINGS.PHI_DEG` is nonempty, `results.PLANE_CROSSINGS_FILE`
names `data/Plane_crossings.npz`. These are repeated events, so one particle
can contribute many times. Plane crossings do not remove ions.

| Array | Interpretation |
| --- | --- |
| `counts`, `energy_sum_eV` | Raw event count and kinetic energy sum in eV, both indexed by `(plane, time, direction, rho, theta)`. Divide the energy sum by counts only in occupied bins to get the mean. |
| `phi_deg`, `direction_labels` | Computational angles in input order modulo 360°, then directions of increasing and decreasing φ. |
| `rho_edges_m`, `theta_edges_rad`, `cell_area_m2` | Minor-radius edges in m, poloidal edges in radians and cell areas in m². |
| `time_edges_s`, `observation_intervals_s` | Planned bin edges and actual intervals clipped at the last update. Empty late bins can have zero exposure. |
| `n_particles` | Launched population for per-launch normalization. |

See the checkout scripts for [static maps](../misc_scripts/plot_plane_crossings.py)
and [time sequences](../misc_scripts/animate_plane_crossings.py).

### Transport figures

- `plots/launch/` contains initial energy, velocity and emitter diagnostics.
- `plots/IonsVtime.png` summarizes survival. `plots/IonTraces.png` uses
  tracked samples through the first stored terminal state.
- `plots/deposition/Wall_Histogram.png` displays probability density per
  square degree for nonempty runs. The raw `counts` are in `deposition.npz`.
  Combined energy and incidence maps require at least one impact. Toroidal
  incidence is measured from the positive toroidal unit vector over 0°–180°.

### HIDRA plotting coordinates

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

### Interactive trajectory playback and export

The [trajectory viewer](PUBLIC_API.md#trajectory-visualization) reads a
completed transport manifest and resolves its references relative to the
stage's `data/` directory. It maps original particle IDs to the saved
position and velocity columns and uses the saved steps and timestamps.
By default, an active marker disappears at the first saved step greater than or equal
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

## Manifests and completion

The manifest records `schema_version`, `stage`, `complete`, `configuration`
and `results`. Arrays live in `data/`. Keep the original JSON, software
version, environment and external data provenance with each scientific
result. See the [data policy](RELEASE_CONTENTS.md#data-policy).

### Ancestor handoffs and validation

A missing, incomplete or incompatible ancestor blocks downstream work.
The resolver checks stage names, schema version, inherited settings,
surface membership, grid coordinates and required files. Before writing,
the workflow rechecks the ancestor revisions under the setup claim.
A missing output manifest or `"complete": false` indicates that readers
cannot use the stage yet.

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

[Back to the input reference](INPUTS.md) · [Back to the README](../README.md)
