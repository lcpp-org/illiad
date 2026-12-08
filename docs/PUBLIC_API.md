# ILLIAD Public API

This document defines the public interface on the ILLIAD v2.0 release branch. Interfaces
not listed here are implementation details even when they are importable from
a source checkout.

The installed commands and their nested JSON inputs support basis generation, magnetic tracing,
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

From the project directory, after preparing the basis files named in the
magnetic JSON:

```python
import numpy as np

from illiad.config import resolve_config
from illiad.mesh import load_field

resolved = resolve_config("input_files/v2_magnetic.example.json", "magnetic")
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

| Command | Status | Purpose | Configuration |
| --- | --- | --- | --- |
| `illiad-fieldsolver` | Active | Generate reusable magnetic basis arrays and JSON sidecars from coil geometry. | `input_files/v2_fieldsolver.example.json` |
| `illiad-poincare` | Active | Trace field lines and reconstruct Poincare surfaces. | `input_files/v2_magnetic.example.json` |
| `illiad-flux-profile` | Active | Reconstruct a v2 profile and optionally generate scalar and electric fields. | `input_files/v2_flux_profile.example.json` |
| `illiad-boris` | Active | Run full-orbit test-ion transport. | `input_files/v2_ion_transport.example.json` |

Pass one UTF-8 JSON file as `INPUTS` or `--inputs INPUTS`. Relative paths
resolve from the invocation directory. Each command accepts `--help`.
The three stage commands require an `ANALYSIS` object and accept `--rerun`
to archive and replace an existing leaf. Invalid input exits with status 2, workflow
failure exits with status 1, and successful completion exits with status 0.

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

### `v2_magnetic.example.json`

The magnetic input, optional `--rerun`, indexed numerical products and
manifest results are documented in the [magnetic stage contract](IO_ARCHITECTURE.md#magnetic-analysis).
The longer `poincare_inputs.example.json` illustrates a 1,000-spin run using the same schema.

### `v2_flux_profile.example.json`

Run `illiad-flux-profile INPUTS` or call
`illiad.workflows.flux.run_flux_profile(resolve_config(INPUTS, "flux_profile"))`.
Both use the completed magnetic parent. `--rerun` (Python `rerun=True`)
archives an existing leaf profile. A successful call returns the same results
dictionary published in the manifest.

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
from illiad.config import resolve_config
from illiad.workflows.transport import run_ion_transport

resolved = resolve_config("input_files/v2_ion_transport.example.json", "ion_transport")
results = run_ion_transport(resolved)
```

`illiad-boris --inputs INPUTS` uses this workflow. Both interfaces require
completed magnetic and profile ancestors. `rerun=True` in Python corresponds
to `--rerun`. The return value is the published transport results dictionary.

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
plots and a log. `Boris.integrate` advances prepared ions with PyTorch meshes
and returns wall hits and strided particle histories in memory. Its optional
`ion_density` argument takes a mesh or scalar of background ion number density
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

data = "output/EXAMPLE_BFIELD/data"
index = 0
fig = poincare_figure(load_plane(data, index), load_plane_coordinates(data)[index],
                      minor_radius=0.19)
try:
    fig.savefig("section.pdf")
finally:
    plt.close(fig)
```

`connection_length_figure` takes the launch radii and connection lengths in
metres and marks the detected LCFS. `flux_by_surface_figure` takes the saved
clipped flux in Wb and the already normalized values. Choose the labeling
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

## Trajectory visualization

`illiad.visualization.animate_ions` uses fastplotlib for interactive 3D ion
playback and PNG/MP4 export. Pass `StagePaths` for one completed v2 transport
run. Visualization reads the recorded stage products and writes media only
when you supply `output`.

```python
from illiad.stages import StagePaths
from illiad.visualization import animate_ions

run = StagePaths("EXAMPLE_BFIELD", "EXAMPLE_PROFILE", "trace-001")
animate_ions(run, particle_ids=[0, 4, 12], color="energy")
animate_ions(run, frame=8, resolution=(1920, 1080), output="IonTracePreview.png")
animate_ions(run, history="path", frame_stride=2, fps=60, output="IonTraceAnim.mp4")
```

- Use original simulated IDs from `trace_sampling.npz["particle_ids"]`.
  The default displays up to 64 evenly spaced tracked columns. Explicit
  selections allow up to 512 particles, or 128 with connected paths. The
  window and the viewer's INFO log report the displayed and tracked counts.
- Seek with the slider, step in either direction or jump to the ends. Drag
  to orbit and scroll to zoom. Play, pause, loop and adjust playback FPS
  in the window. In a script the call returns `None` when the window
  closes. Within an existing Qt application it returns a `QWidget` to retain.
- Use `history="trail"` for fading points, `history="path"` for connected
  paths or `history="none"` for current markers alone. `history_length`
  defaults to 24 and is capped at 256 saved levels. Paths require at least
  two levels of buffer capacity and can still display a run with one saved
  level through its markers. Active markers disappear at the first saved
  level at or after impact. Histories include the first stored terminal
  point, which is the first outside integration state. Paths keep the
  terminal segment visible, and trails fade with age in saved levels.
- `color="solid"` is the default. Use `"particle"` for colors tied to
  original particle IDs, or `"speed"` (km/s) or `"energy"` (eV) for
  colors from the stored velocity and resolved mass. Zero speed and energy
  are valid. The purple-to-yellow scalar range stays fixed and defaults to
  the minimum and maximum across selected valid saved samples, including
  the first terminal sample. Supply `color_range=(low, high)` in the
  corresponding units to compare different runs using the same scale.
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
- The wireframe uses the resolved vessel radii. Approximate port outlines
  are read from `input_files/HIDRA_ports.csv` relative to the current
  directory. Supply another `port_file` or pass `None` to omit them.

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
interfaces. Flat v1 inputs, `IOHandler`, and the v1 flux and SOL command
interfaces are retired. `illiad-fieldsolver` uses the standalone v2 JSON
schema, which breaks compatibility with the v1 invocation and settings.
Each v2 stage publishes its effective
configuration and product references in `manifest.json`. The
[I/O contract](IO_ARCHITECTURE.md) specifies the filenames, axes, units, stage
hierarchy and rerun behavior. Source-only research scripts have their own inputs.
The `fastplotlib_tests` prototypes, their JSON and argument-file formats,
and `illiad.plotting.boris_plotTraceAnim` and
`illiad.plotting.boris_saveTracePreviewFrame` are retired. Historical
multi-run compositions and GIF export are outside the v2 viewer API.
