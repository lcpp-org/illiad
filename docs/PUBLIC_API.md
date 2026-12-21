# ILLIAD Public API

This document defines the public interface on the ILLIAD v2.0 release branch. Interfaces
not listed here are implementation details even when they are importable from
a source checkout.

The Python workflows and CLI use the same JSON inputs for basis generation, magnetic tracing,
flux profiles, and ion transport. The Python namespace also exposes numerical
routines for programmatic research use.

## Versioning Policy

ILLIAD follows [Semantic Versioning 2.0.0](https://semver.org/). The installed
version is available as:

```python
from illiad import __version__
```

For the 1.x series, incompatible changes to active command names, documented
JSON keys, or stable Python utilities require a major release. Minor releases
may add backward-compatible commands, keys, and functionality; patch releases
contain backward-compatible fixes and documentation changes. Interfaces
explicitly labeled provisional are excluded from these stability guarantees.

Numerical results also depend on scientific inputs, dependency versions,
stochastic sampling, and hardware; the version contract does not promise
bitwise-identical output.

## v2 stage configuration

`illiad.config.resolve_config(input_file, stage, invocation_dir=None)` returns
a `ResolvedConfig` exposing stage paths, the source filename and a JSON-native
effective configuration. Invalid inputs or ancestors raise `ConfigError`.
The stage schemas and validation boundaries are documented in
[the I/O contract](IO_ARCHITECTURE.md#nested-stage-inputs).

## Magnetic field interrogation

`illiad.mesh.load_field(resolved.configuration)` returns a NumPy `Mesh`
assembled with the resolved geometry, magnetic periodicity, coil gains,
polarity, signed reference-current normalization, and any active vertical
coil contribution. Evaluation includes the effective error vector in the
laboratory frame. Loading and evaluation require only the resolved inputs and
basis files and create no analysis outputs.

Run the production fieldsolver template first. From the same directory, query
the named basis with the magnetic input.

```python
import numpy as np

from illiad.config import resolve_config
from illiad.mesh import load_field

resolved = resolve_config("input_files/v2_poincare.example.json", "magnetic")
field = load_field(resolved.configuration)

# The same position in each input system for the standard 0.72 m major radius.
B_xyz = field.evaluate([0.77, 0.0, 0.0])
B_from_cyl = field.evaluate([0.77, 0.0, 0.0], coordinates="cylindrical")
B_from_tor = field.evaluate([0.05, 0.0, 0.0], coordinates="toroidal")

points = [[0.05, 0.0, 0.0], [0.10, np.pi / 2, np.pi / 3], [0.15, np.pi, np.pi]]
B = field.evaluate(points, coordinates="toroidal")
B_magnitude = np.linalg.norm(B, axis=-1)
```

| `coordinates` | Input order | Units |
| --- | --- | --- |
| `"xyz"` (default) | `(x, y, z)` | metres |
| `"cylindrical"` | `(R, Z, phi)` | metres, metres, radians |
| `"toroidal"` | `(rho, theta, phi)` | metres, radians, radians |

Positive `phi` is clockwise from +X viewed from +Z. The geometrical poloidal
angle `theta` starts outboard and increases toward +Z. Angles can be negative
or exceed a full turn. At zero minor radius the poloidal angle is undefined
and evaluation uses zero by convention.

`Mesh.evaluate` interpolates Cartesian components trilinearly in geometric
`(rho, theta, phi)`. It aligns corners across the sector seam, rotates the
result into the laboratory frame and adds the uniform error field once.
Interpolating a rotating vector can change its magnitude between nodes.

`Mesh.evaluate` accepts lists and NumPy arrays shaped `(3,)` or `(N, 3)`.
It returns float64 laboratory Cartesian `(Bx, By, Bz)` in tesla with the
input shape, including an empty `(0, 3)` batch. Each point must be finite and
satisfy `0 <= rho <= a`, where `a` is the mesh minor radius. The evaluator
allows float64 roundoff at the outer boundary and uses a common radius for
queries within roundoff of an interior radial node. Invalid points raise
`ValueError` for the whole query. Batches loop over the single-point
interpolator and are intended for moderate-sized queries. To obtain a unit
direction, divide by the magnitude where it is positive. The field direction
is undefined at zero magnitude.

## Installed Commands

| Command | Python call | Purpose | Configuration |
| --- | --- | --- | --- |
| `illiad fieldsolver INPUTS` | `illiad.fieldsolve(path)` | Generate reusable magnetic basis arrays from coil geometry. | `input_files/v2_fieldsolver.example.json` |
| `illiad poincare INPUTS` | `illiad.poincare(path)` | Trace field lines and reconstruct Poincare surfaces. | `input_files/v2_poincare.example.json` |
| `illiad flux-profile INPUTS` | `illiad.flux_profile(path)` | Reconstruct a flux profile and optionally generate scalar and electric fields. | `input_files/v2_flux_profile.example.json` |
| `illiad boris INPUTS` | `illiad.boris(path)` | Run full-orbit test-ion transport. | `input_files/v2_ion_transport.example.json` |

Pass the path to one JSON file. Relative paths resolve from the working
directory. Use `illiad --help`, `illiad <command> --help` or `illiad --version`.
The module form accepts the same arguments, for example
`python -m illiad flux-profile profile.json`.

The CLI exits with 0 on success, 2 for usage or configuration errors and 1 for workflow failures.

After `import illiad`, pass a string or `pathlib.Path` to any workflow.
All four inputs require `ANALYSIS.MACHINE` and `ANALYSIS.BASIS`.
Poincaré adds `ANALYSIS.BFIELD` to identify the magnetic configuration.
The profile and transport inputs retain that identifier and add
`ANALYSIS.PROFILE` and then `ANALYSIS.RUN`.
`fieldsolve` returns `None` and protects the named basis. The three
downstream workflows also accept an existing
`ResolvedConfig` for the matching stage and return the results dictionary
published in the manifest. Python callers receive exceptions directly.

Existing stages cause an error by default. To archive and replace a leaf
stage, use `--rerun` or the keyword-only argument `rerun=True`, as in
`illiad.poincare("magnetic.json", rerun=True)`. Field generation has no
rerun option. See the [guarded Python example](../README.md#run-the-same-workflow-from-python)
for multiprocessing.

## JSON Configuration Interface

The templates in the command table above contain complete example inputs.
Copy a template to a filename ending in `.json` before customizing
it; ordinary JSON files are ignored so run-specific inputs are not committed
accidentally. Values use JSON types, array-like values use arrays, and optional
values use `null`.

### `v2_fieldsolver.example.json`

The [basis generation contract](IO_ARCHITECTURE.md#magnetic-basis-generation)
defines the geometry, mesh counts, coil set entries, and output safety policy.
The production template supplies all three HIDRA bases used by the magnetic
example. Use `v2_fieldsolver_smoke.example.json` for an inexpensive check.

### `v2_poincare.example.json`

`illiad.poincare(path)` follows the field in geometric toroidal angle and
returns the magnetic manifest results. `TOROIDAL_DIRECTION` gives the
forward sign (+1 clockwise, −1 counterclockwise). `TOROIDAL_TURNS_FILE`
names the per-launch turn totals under `data/`.

The magnetic input, optional `--rerun`, indexed numerical products and
manifest results are documented in the [magnetic stage contract](IO_ARCHITECTURE.md#magnetic-analysis).

### `v2_flux_profile.example.json`

Run `illiad flux-profile INPUTS` or call
`illiad.flux_profile(path)`.
Both use the completed magnetic parent. `--rerun` (Python `rerun=True`)
archives an existing leaf profile. A successful call returns the same results
dictionary published in the manifest.

By default, `FLUX.STRAIGHT_ANGLE` and `FLUX.PLOT_STRAIGHT_ANGLE` save numerical
straight-angle coordinates and their plots on the `FLUX.NPHI` reconstruction
planes. Set `STRAIGHT_ANGLE=false` to disable both unless explicitly requesting
straight-angle plots, or set `PLOT_STRAIGHT_ANGLE=false` to keep coordinates
without plots. The optional controls are `SL_NTHETA`
(64), `SL_MODES` (8), `SL_REGULARIZATION` (1e-8), and `SL_MAX_REL_ERROR` (0.03
of cross-section diameter). The manifest points to `data/straight_angle` and
its `diagnostics.json`. Each plane NPZ stores `(surface, multiplicity, lobe)`
rows and Fourier coefficients for `(R−R0, Z)` in metres in the order
`[1, cos(θ), …, cos(Mθ), sin(θ), …, sin(Mθ)]`. `return_offset` identifies the
chart within the stored toroidal interval. Island charts may permute across
its seam. `frequency_per_return` counts local poloidal turns per
return to that chart. `iota_sl` is its phase slope per computational toroidal
turn. `global_iota` and `rational_iota` come from flux-surface classification.

For a new exponent on an existing gridded profile, call
`illiad.flux.shape_profile(psi_norm_grid, alpha)`. The function returns a new
dimensionless array. `FluxGradientor.electric_field(scalar, lcfs_reader=...)`
takes the prepared array directly. Its optional LCFS reader returns
`(theta_rad, radius_m)` for a target angle in degrees when masking is enabled.
For a geometric fit in Python,
`illiad.flux.fourier.fit_fourier_contour(theta, radius, *, modes, regularization, max_gap)`
accepts local radians and metres, with the gap limit in radians. It returns a
callable contour with coefficients in `[a0, a1, b1, ..., aM, bM]` order.
`FluxCalculator.integrate_flux(contour, center, phi, field, err_abs, err_rel)`
integrates the signed toroidal flux in webers. The center is vessel-relative
`(theta_rad, radius_m)` and the toroidal angle is in computational radians.
The [profile contract](IO_ARCHITECTURE.md#flux-profile) gives the file names,
units, coordinate conventions, and an example.

### `v2_ion_transport.example.json`

```python
import illiad

results = illiad.boris("input_files/v2_ion_transport.example.json")
```

`illiad boris INPUTS` uses this workflow. Both interfaces require
completed fieldsolver, magnetic and profile ancestors. `rerun=True` in Python corresponds
to `--rerun`. The return value is the published transport results dictionary.

`SAMPLING.POLOIDAL_ANGLE` defaults to `"geometric"`. Use `"straight"` to space
emitters uniformly in straight-line poloidal angle on the existing launch
contour. The parent profile must supply an accepted single-loop chart for
`LAUNCH_SURFACE_INDEX` on every requested emitter plane. Use matching profile
and emitter planes, for example by setting both `NPHI` values to the same count.

The resolver stores the profile LCFS in `FLUX.LCFS_INDEX`. Omitting
`SAMPLING.LAUNCH_SURFACE_INDEX` or setting it to `null` selects that LCFS for
ion initialization. To reuse the profile and its electric field with a different
emitter geometry, supply a zero-based Poincaré surface index from the magnetic
manifest's `results.AVAILABLE_SURFACE_INDICES`. The returned results record
`SELECTED_LCFS_INDEX` and the effective `LAUNCH_SURFACE_INDEX`.

Each launch plane uses the flux Fourier fitter with the profile's fitting settings
and the selected row's own local center. Signed shell offsets follow the local
radial rays. The analytical outward normal supplies the emission direction when
the electric field is zero or invalid.

The workflow prepares the emitter-major initial conditions and publishes numerical arrays,
plots and a log. `Boris.integrate` advances prepared ions with native Warp grids
and returns wall hits and strided particle histories in memory. Its optional
`ion_density` argument takes a Warp scalar grid or scalar of background ion number density
in m⁻³. `setConditions` accepts the background temperature `T_b_eV`, charge
state `Z_b`, and shared neutral and ion mass `m_gas_amu`. With Coulomb enabled,
the prepared ions must share their mass and charge. The
[transport contract](IO_ARCHITECTURE.md#ion-transport) specifies the field
units, potential prescriptions, collision inputs and output conventions.

## Static figures

`illiad.plotting` constructs Matplotlib figures from prepared data. The
caller owns returned figures and can save them in any Matplotlib format.
Automated workflows save and close their own PNG figures and support
`MPLBACKEND=Agg`.

```python
import matplotlib.pyplot as plt

from illiad.plotting import poincare_figure
from illiad.poincare_io import load_plane, load_plane_coordinates

data = "output/HIDRA/standard/magnetic/EXAMPLE_BFIELD/data"
index = 0
fig = poincare_figure(load_plane(data, index), load_plane_coordinates(data)[index],
                      minor_radius=0.19)
try:
    fig.savefig("section.pdf")
finally:
    plt.close(fig)
```

`toroidal_turns_figure` takes launch radii in metres, toroidal turn totals,
the detected LCFS index and the launch φ in degrees. It marks the LCFS.
For independently supplied physical connection lengths in metres, use
`connection_length_figure`.

`flux_by_surface_figure` takes the saved clipped flux in Wb and the
already normalized values. Choose the labeling
with `outward=True` for outward normalized flux or `outward=False` for the
historical inward complement. `FluxCalculator.flux_figure` continues to
default to the inward complement.

The retained `boris_plot*` functions return a figure when `plot_dir` is
omitted. Passing `plot_dir` saves and closes it with its established name.
For `boris_plotTraces`, supply `saved_steps` and `particle_ids` from
`trace_sampling.npz` and `impact_ids` and `impact_steps` from the
`particle_ids` and `impact_step` keys in `impacts.npz`. This draws each
history through the first stored terminal position. Supplying positions
alone draws every supplied sample. See the [transport output contract](IO_ARCHITECTURE.md#ion-transport)
for angle conventions and wall-map units.

### UIUC colors for Matplotlib

`illiad.colors` exposes the historical Illinois palette and its Matplotlib
colormap. The colormap is available as a reusable object with no global
registration. It uses 256 linearly interpolated lookup entries. The color
stops at 0, 0.01, 0.05, 0.50, 0.75 and 1 are storm gray, dark storm gray,
Illinois blue, Illinois blue, Illinois orange and Illinois orange.

```python
from illiad.colors import UIUC, UIUC_CMAP

ax.plot(x, y, color=UIUC["il_blue"])
scatter = ax.scatter(x, y, c=energy_ev, cmap=UIUC_CMAP, vmin=0, vmax=20)
ax.figure.colorbar(scatter, ax=ax, label="Energy (eV)")
```

## Trajectory visualization

`illiad.visualization.animate_ions` uses fastplotlib for interactive 3D ion
playback and PNG/MP4 export. Pass `StagePaths` for one completed v2 transport
run. Visualization reads the recorded stage products and writes media only
when you supply `output`.

```python
from illiad.stages import StagePaths
from illiad.visualization import animate_ions

run = StagePaths("HIDRA", "standard", "EXAMPLE_BFIELD", "EXAMPLE_PROFILE", "typ-001")
animate_ions(run, particle_ids=[0, 4, 12], color="energy")
animate_ions(run, frame=8, resolution=(1920, 1080), output="IonTracePreview.png")
animate_ions(run, history="path", frame_stride=2, fps=60, output="IonTraceAnim.mp4")
```

- Use original simulated IDs from `trace_sampling.npz["particle_ids"]`.
  With no explicit IDs or limit, the default displays up to 64 evenly
  spaced tracked columns. Set `max_particles` to change the automatic
  count or set a limit on explicit IDs. Explicit IDs are displayed in the
  order supplied. The window and the INFO log report the selected, tracked,
  and simulated counts along with the history mode.
- Seek with the slider, step in either direction or jump to the ends. Drag
  to orbit and scroll to zoom. Play, pause, loop and adjust playback FPS
  in the window. In a script the call returns `None` when the window
  closes. Within an existing Qt application it returns a `QWidget` to retain.
- Use `history="trail"` for fading points, `history="path"` for connected
  paths or `history="none"` for current markers alone. The default
  `history_length=24` is measured in saved levels. The viewer reports
  `selected particles × history_length` when history is enabled and raises
  an error if that exceeds `max_history_samples=131_072`. Each connected
  path uses a separate line graphic and requires a history length of at
  least two. Use marker-only mode for large populations. Histories include
  the first stored terminal point. Paths retain the terminal segment and
  trails fade with age in saved levels.
- With the default `show_deposition=False`, markers disappear at the first
  saved level at or after the recorded impact step. Enable
  `show_deposition=True` to retain them at their stored terminal positions
  through the final saved level in any history mode. The position is the
  first-outside integration state and may differ from the geometric wall
  intersection. In energy mode deposited markers use the colormap color
  for 0 eV under the same normalization and clipping as active markers.
  This display convention leaves the saved impact energy and automatic
  scalar limits untouched. With solid, particle or speed coloring,
  deposited markers use Storm gray. The accumulated pattern covers the
  selected tracked particles and can differ from the quantitative
  wall-deposition histogram for the simulated population.
- `color="solid"` is the default. Use `"particle"` for colors tied to
  original particle IDs, or `"speed"` (km/s) or `"energy"` (eV) for scalar
  colors from the stored velocity and resolved mass. Scalar `cmap` accepts
  registered Matplotlib names, colormap objects, and the alias `"UIUC"`.
  The default `"plasma"` string uses the O3 0.20–1.00 colormap segment.
  Other names and all colormap objects use their full range. The scalar
  limits stay fixed across frames. The automatic limits are the minimum
  and maximum across the selected valid saved samples, including the
  first terminal sample. Pass `color_range=(low, high)` with finite
  `0 <= low < high` in the corresponding units to skip that scan. Values
  outside the limits use the nearest end color.
- `marker_size=8` controls the current markers in pixels. Fading trail
  points are half that size.
- A PNG requires a zero-based saved `frame` index. `frame_stride`
  selects saved levels for playback and MP4, including the final saved
  level. The readout uses saved position time (`tₓ`) and, with
  speed or energy colors, the saved velocity time (`tᵥ`). FPS sets a
  uniform presentation rate even when the last physical sampling interval
  is shorter. History length is measured in saved levels before applying
  presentation stride.
- PNG and MP4 return the output `Path`. `resolution` is
  `(width, height)` in pixels and defaults to `(1920, 1080)` for export.
  H.264 MP4 uses YUV420p and requires even dimensions. Frames stream to
  FFmpeg using the same scene and initial camera as interactive playback.
- The full vessel wireframe uses the resolved radii, with axes hidden.
  `wire_alpha` is between 0 and 1 and defaults to 128/255.
  Port outlines use `input_files/HIDRA_ports.csv` relative to the working
  directory. Enable `label_ports=True` for RLP and HIDRA-MAT. Both labels
  use the CSV poloidal angle and sit 0.045 m outside the torus surface.
  The shared registration `phi_comp = (162° − phi_csv) mod 360°` places
  RLP at 306° and HIDRA-MAT at 90°. Supply another `port_file` or pass
  `None` to omit both outlines and labels.
- Enable `show_compass=True` for the 0.18 m compass rose in the laboratory
  XY plane at `z = -RMINOR_M - 0.015 m`. The historical HIDRA north is
  the CSV zero meridian, 162° clockwise from +X viewed from +Z.
  The compass and ports use laboratory coordinates independently of coil
  rotation and static wall-display offsets.

### Research script

Use the [source-checkout script](../misc_scripts/animate_ions.py) with
ILLIAD installed. Run it directly with Python and supply the actual
magnetic, profile and transport identifiers. Use `--basis` for a basis other
than `standard` and `--output-root` if the
run is outside the default `output/` directory.

```bash
python misc_scripts/animate_ions.py MAGNETIC_ID PROFILE_ID TRANSPORT_ID
python misc_scripts/animate_ions.py MAGNETIC_ID PROFILE_ID TRANSPORT_ID --output IonTraceAnim.mp4
python misc_scripts/animate_ions.py MAGNETIC_ID PROFILE_ID TRANSPORT_ID --frame 35 --output preview.png
```

The script defaults to UIUC energy colors from 0 to 20 eV, up to 30,000
tracked particles, 4 px markers, no history, a saved-level stride of 2,
and a full wireframe at 0.3 opacity. Deposition is enabled by default.
Use `--deposition` to enable it explicitly or `--no-deposition` to hide
markers after impact. If enabled, history defaults to 24 saved levels.
The script displays the port outlines, RLP and HIDRA-MAT labels, and
the compass rose. The default playback rate is 60 FPS. MP4 defaults to
3840 × 2160 at 120 FPS and includes the final saved level. Use
`--resolution WIDTH HEIGHT`, `--fps`, and `--help` for overrides.

The equivalent large-population export using the Python API is

```python
animate_ions(
    run,
    max_particles=30_000, color="energy", cmap="UIUC", color_range=(0, 20),
    marker_size=4, history="none", show_deposition=True, show_compass=True, label_ports=True,
    wire_alpha=0.3, frame_stride=2, fps=120, resolution=(3840, 2160),
    output="IonTraceAnim.mp4",
)
```

Install `.[viewer]` for graphics and `.[viewer,export]` for MP4. Offscreen
export requires a usable WGPU adapter. When running an export environment
without Qt, set `RENDERCANVAS_FORCE_OFFSCREEN=1` before starting Python
to select the offscreen backend during fastplotlib import. The numerical
workflows and the import of `animate_ions` require no graphics adapter.
Fastplotlib is the sole supported animation backend. The viewer supports
one run at a time with a fixed export camera.

Playback and offscreen export were exercised with the following graphics
stacks on software Vulkan (Mesa llvmpipe). The Qt smoke tests used the
offscreen platform. Both environments used PySide6 6.8.0.2 and
imageio-ffmpeg 0.6.0 with FFmpeg 7.0.2.

| fastplotlib | pygfx | wgpu | rendercanvas |
| --- | --- | --- | --- |
| 0.6.1 | 0.15.3 | 0.29.0 | 2.6.3 |
| 0.7.0 | 0.17.0 | 0.33.0 | 3.1.0 |

## Python API and output compatibility

The [Python namespace](PUBLIC_NAMESPACE.md) lists the stage and numerical
interfaces. Flat v1 inputs, `IOHandler`, and the v1 flux commands are
retired. Schema 3 requires a managed fieldsolver ancestor.
Regenerate previous trees using the current JSON templates.
Each v2 stage publishes its effective
configuration and product references in `manifest.json`. The
[I/O contract](IO_ARCHITECTURE.md) specifies the filenames, axes, units, stage
hierarchy and rerun behavior. Source-only research scripts have their own inputs.
The `fastplotlib_tests` prototypes, their JSON and argument-file formats,
and `illiad.plotting.boris_plotTraceAnim` and
`illiad.plotting.boris_saveTracePreviewFrame` are retired. Historical
multi-run compositions and GIF export are outside the v2 viewer API.
