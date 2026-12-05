# ILLIAD Public API

This document defines the public interface on the ILLIAD v2.0 release branch. Interfaces
not listed here are implementation details even when they are importable from
a source checkout.

ILLIAD is research software for a staged field-line, flux-surface, SOL, and
impurity-ion transport workflow. Its primary interface is the installed
command set and JSON configuration files; selected analysis classes are also
available for programmatic use.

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

## Installed Commands

| Command | Status | Purpose | Configuration |
| --- | --- | --- | --- |
| `illiad-poincare` | Active | Trace field lines and reconstruct Poincare surfaces. | `input_files/v2_magnetic.example.json` |
| `illiad-flux-profile` | Active | Reconstruct a v2 profile and optionally generate scalar and electric fields. | `input_files/v2_flux_profile.example.json` |
| `illiad-boris` | Active | Run full-orbit lithium-ion transport. | `input_files/v2_ion_transport.example.json` |

Pass one UTF-8 JSON file as `INPUTS` or `--inputs INPUTS`. The file must
contain an `ANALYSIS` object. Relative paths resolve from the invocation
directory. Each command accepts `--help` and `--rerun`; the latter archives
and replaces an existing leaf. Invalid input exits with status 2, workflow
failure exits with status 1, and successful completion exits with status 0.

## JSON Configuration Interface

The templates in the command table above contain complete example inputs.
Copy a template to a filename ending in `.json` before customizing
it; ordinary JSON files are ignored so run-specific inputs are not committed
accidentally. Values use JSON types, array-like values use arrays, and optional
values use `null`.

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
and returns wall hits and strided particle histories in memory. The
[transport contract](IO_ARCHITECTURE.md#ion-transport) specifies the field
units, potential prescriptions, collision inputs and output conventions.

## Python API

The preferred import root is `illiad`. Former `classes.*`, `utility.*`, and
`plot_funcs.*` packages have been removed.

### Stable Utilities

```python
from illiad import __version__
from illiad.utilities.run_config import (
    load_inputs_json,
    merge_input_params,
    normalize_phi_gens,
)
```

| Import | Contract |
| --- | --- |
| `__version__` | Installed version string. |
| `load_inputs_json(path, label="Inputs")` | Load a top-level JSON object or exit with a readable input error. |
| `merge_input_params(defaults, overrides=None)` | Return a shallow defaults copy updated by supplied overrides. |
| `normalize_phi_gens(input_params)` | Mutate and return the mapping after deriving or normalizing `PHI_GENs`. |

### Provisional Research Interfaces

The following analysis objects and helper functions are documented for
programmatic research use, but their constructors, methods, and detailed
return formats are not part of the stable 1.x compatibility contract. The
installed commands and JSON interfaces above are the stable workflow surface.

```python
from illiad.io import IOHandler
from illiad.mesh import Mesh, TorchMesh
from illiad.particle import Particle, FieldLine, Ion
from illiad.poincare import Poincare
from illiad.flux import FluxCalculator, FluxInterpolator, FluxGradientor
from illiad.sol import (
    CrossingChunk,
    NpyPlaneCrossingSource,
    PlaneCrossingSource,
    SOLDensity,
    SOLPotential,
    SOLRegularizer,
    SOLTracer,
    open_plane_crossing_source,
)
from illiad.boris import Boris
from illiad.collisions import Collisions
from illiad.utilities.coordtrans import RTP_to_XYZ, XYZ_to_RTP
from illiad.utilities.point_generators import (
    generateSeedShells,
    generate_MB_velocities,
    ionInitializer,
)
from illiad import plotting
```

| Object | Constructor and documented methods |
| --- | --- |
| `IOHandler` | `IOHandler(run_name)`; logging, subdirectory, NumPy, CSV, figure, and input-boilerplate methods |
| `Mesh` | `Mesh(R0=0.72, a=0.19)`; field/scalar loading, perturbation, rotation, and interpolation methods |
| `TorchMesh` | `TorchMesh(R0=0.0, a=0.0)`; torch field/scalar loading, interpolation, weight, and return methods |
| `Poincare` | `Poincare(field, *, solver, rtol, atol, workers)` traces lines with `trace_line` or `trace_lines`. `run(seeds_rtp, spins, nplanes, *, double_line=False, on_trace=None)` returns ordered crossings, connection lengths, available launch indices and the detected inner LCFS. The optional `on_trace(trace)` callback runs in the parent process once per consumed directional integration. |
| `FluxCalculator` | `FluxCalculator(io_handler, field, input_params)`; `run` |
| `FluxInterpolator` | `FluxInterpolator(io_handler, field, input_params)`; `run` |
| `FluxGradientor` | `FluxGradientor(io_handler, field, input_params)`; `run` |
| `SOLTracer` | `SOLTracer(io_handler, magnetic_field, input_params)`; `build_initial_conditions`, `log_inputs`, `trace`, `plot`, `run` |
| `SOLRegularizer` | `SOLRegularizer(io_handler, input_params, crossing_source=None)`; `run` |
| `SOLDensity` | `SOLDensity(io_handler, input_params)`; `run` |
| `SOLPotential` | `SOLPotential(io_handler, input_params)`; `run` |
| `Boris` | `Boris(io_handler, anlys_name="Boris", tag=None)`; condition, solver, output, diagnostic, and `run` methods |
| `Collisions` | Collision-model resolution and ion-neutral and ion-ion numerical operators |

`illiad.sol` also exports `build_torch_magnetic_field`,
`load_lcfs_boundary`, `load_poincare_settings`,
`minimum_boundary_distance`, `resolve_device`, `CrossingChunk`,
`PlaneCrossingSource`, `NpyPlaneCrossingSource`, and
`open_plane_crossing_source`.

## Output and Data Compatibility

The directory convention `output/<run>/logs`, `output/<run>/data`, and
`output/<run>/plots` is supported. Stage outputs are contracts between stages
of the same ILLIAD release, not yet stable cross-version interchange formats.

## Explicitly Non-Public Interfaces

- Modules under `illiad.cli` and their `main()` functions.
- `misc_scripts`, including the current density and potential prototypes.
- `fastplotlib_tests`, notebooks, scratch scripts, and unpublished helpers.
- Generated arrays not explicitly documented above and local output trees.

An internal Python interface becomes public only when it is listed here and
exported through an `illiad` namespace.
