```
    ----------------------------------------------------
    |  ██╗██╗    ██╗    ██╗ █████╗ ██████╗             |
    |  ██║██║    ██║    ██║██╔══██╗██╔══██╗            |
    |  ██║██║    ██║    ██║███████║██║  ██║            |
    |  ██║██║    ██║    ██║██╔══██║██║  ██║            |
    |  ██║██████╗██████╗██║██║  ██║██████╔╝            |
    |  ╚═╝╚═════╝╚═════╝╚═╝╚═╝  ╚═╝╚═════╝             |
    | ILlinois Lagrangian Ion Advection and Deposition |
    ----------------------------------------------------
```

# ILLIAD

**ILLIAD** ( **IL**linois **L**agrangian **I**on **A**dvection and **D**eposition) is a Python
modeling framework for reconstructing three-dimensional magnetic and
electrostatic fields and simulating trace impurity-ion transport through the
scrape-off layer (SOL).

The code was developed for lithium evaporation experiments in the HIDRA
stellarator at the University of Illinois Urbana-Champaign. ILLIAD connects
reconstructed HIDRA fields to kinetic particle tracing so wall-deposition
patterns can be compared with magnetic topology, background-plasma models,
and lithium ion dynamics.

## Release Status

This branch prepares the v2.0/JOSS release. The package metadata currently
reports version 1.1.0. See [the public API](docs/PUBLIC_API.md) for the
supported commands on this branch and [the changelog](CHANGELOG.md) for
earlier releases.

## Features

- Reconstruct HIDRA vacuum magnetic fields from coil geometry with
  Biot-Savart integration and fitted field corrections.
- Trace field lines, generate Poincare sections, identify the last closed flux
  surface (LCFS), and diagnose low-order island chains from measured
  rotational transform.
- Integrate toroidal flux and interpolate normalized interior profiles with
  independent 2-D or periodically wrapped local 3-D RBF fits.
- Trace open SOL field lines on CPU or CUDA with the PyTorch-backed
  `SOLTracer`, retaining compact plane-sorted crossing data, and regularize
  saved crossings onto the package-standard scalar-field mesh.
- Generate a Cartesian electric field from either a newly interpolated flux
  profile or an existing regular scalar field.
- Advance lithium ions with a Boris-Buneman full-orbit pusher, optional
  ion-neutral and ion-ion collisions, wall termination, trace capture, and
  deposition diagnostics.

## Repository Layout

- `illiad/cli/`: adapters behind the installed commands.
- `illiad/sol/`: official SOL tracing, regularization, profile, and shared
  LCFS analyses.
- `illiad/flux/`: flux calculation, interpolation, and gradient analyses.
- `illiad/mesh/`: NumPy-backed `Mesh` and PyTorch-backed `TorchMesh` classes.
- `illiad/`: Poincare, Boris, collision, particle, IO, and plotting code.
- `misc_scripts/`: source-only research and plotting scripts. They are not
  installed and are not public API.

- `input_files/*.example.json`: tracked configuration templates.
- `input_files/`: tracked reference inputs plus ignored local JSON overrides
  and generated scientific data.
- `output/`: generated logs, arrays, and plots.
- `fastplotlib_tests/`: standalone interactive trace viewers.

Release artifact contents are summarized in
[`docs/RELEASE_CONTENTS.md`](docs/RELEASE_CONTENTS.md).

## Requirements and Installation

ILLIAD requires Python 3.11. Current development uses NumPy 2.3.1, SciPy
1.16.0, Matplotlib 3.10.3, pandas 2.3.1, tqdm 4.67.1, PyTorch 2.7.1, Pillow,
and torchrbf. Production-size SOL and ion tracing are intended for a
CUDA-capable GPU, although supported analyses can fall back to CPU.

From a source checkout:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
pip install -e .
```

Replace `cu126` with the appropriate PyTorch build for the local system.
On the Campus Cluster, run `module load python/3.11.11` followed by
`unset PYTHONPATH PYTHONHOME` before creating or activating the environment.
Set `export PYTHONNOUSERSITE=1` to exclude user-site packages. Use the same
setup in batch scripts: activating a virtual environment alone does not remove
inherited `PYTHONPATH` entries such as `scratch/mypython3` or another Python
version's packages.

The [cluster documentation](https://docs.ncsa.illinois.edu/systems/icc/en/latest/user_guide/software.html#python-on-the-campus-cluster)
recommends group project space for persistent software installations; scratch
software may be removed. If package directories remain but files such as
`matplotlib/pyplot.py` and package `__init__.py` files are missing, create a fresh
environment and reinstall the dependencies. Preserve the old environment until
the replacement passes import checks; changing `PYTHONPATH` cannot restore
missing files.

Optional fitting, viewer, and export dependencies are available as extras:

```bash
pip install -e ".[fitting,viewer,export]"
```

## Commands

Installing ILLIAD provides the following `illiad-*` commands. Each accepts
JSON inputs.

```bash
illiad-fieldsolver --inputs input_files/fieldsolver_inputs.example.json
illiad-poincare --inputs input_files/v2_magnetic.example.json
illiad-flux-profile --inputs input_files/v2_flux_profile.example.json
illiad-flux-calc --inputs input_files/flux_calc_inputs.example.json
illiad-flux-grad --inputs input_files/flux_grad_inputs.example.json
illiad-sol-trace --inputs input_files/sol_trace_inputs.example.json
illiad-sol-regularize --inputs input_files/sol_regularize_inputs.example.json
illiad-sol-density --inputs input_files/sol_density_inputs.example.json
illiad-sol-potential --inputs input_files/sol_potential_inputs.example.json
illiad-boris --inputs input_files/v2_ion_transport.example.json
```

The tracked templates may be passed directly to their commands, although
analyses still require their documented upstream field or run data. Before
customizing a template, copy it to the same directory without `.example`:

```bash
cp input_files/v2_magnetic.example.json input_files/poincare_inputs.json
illiad-poincare --inputs input_files/poincare_inputs.json
```

Working `*.json` files are ignored by Git. This keeps run-specific settings
out of commits without hiding the release templates.

Each active command also accepts the JSON path positionally:

```bash
illiad-poincare input_files/poincare_inputs.json
```

Supply either the positional path or `--inputs`, but not both.

All relative inputs and the `output/` tree are resolved from the process
working directory. The preferred Python imports include:

```python
from illiad.io import IOHandler
from illiad.mesh import Mesh, TorchMesh
from illiad.flux import FluxCalculator, FluxInterpolator, FluxGradientor
from illiad.sol import SOLDensity, SOLPotential, SOLRegularizer, SOLTracer
```

See [`docs/PUBLIC_API.md`](docs/PUBLIC_API.md) for command and configuration
contracts and [`docs/PUBLIC_NAMESPACE.md`](docs/PUBLIC_NAMESPACE.md) for
public imports.

## Analysis Workflow

### 1. Trace Poincare surfaces

Start from `input_files/v2_magnetic.example.json` and copy it before
changing run-specific values:

```bash
illiad-poincare --inputs input_files/v2_magnetic.example.json
```

The v2 command writes indexed NumPy planes, plots, a log and a manifest to
`output/<ANALYSIS.NAME>/` by default. The manifest records the available
launch surfaces and detected LCFS. See the
[magnetic stage contract](docs/IO_ARCHITECTURE.md#running-and-reading-a-magnetic-stage).

### 2. Reconstruct a profile and generate fields

Use the same `ANALYSIS.NAME` as the completed magnetic stage. Give the profile
its own `ANALYSIS.PROFILE`, for example `LCFS32`.

```bash
illiad-flux-profile --inputs input_files/v2_flux_profile.example.json
```

The default `FLUX.PRODUCT="fields"` saves the reconstructed surface flux,
interpolated normalized flux, shaped scalar, and Cartesian negative gradient.
Set `FLUX.PRODUCT="reconstruction"` and omit `INTERPOLATION` and `GRADIENT`
to save just the surface products. Set `FLUX.LCFS_INDEX` to any available
launch index, or use `null` to accept the detected LCFS.

Results, figures, and logs appear under `output/<NAME>/profiles/<PROFILE>/`.
Use the completed manifest to locate the arrays. The legacy flux commands
remain available for flat inputs. See the [profile contract](docs/IO_ARCHITECTURE.md#flux-profile)
for array layouts, alpha scans, voltage scaling, and supplied potentials.

### 3. Trace the SOL

Configure the magnetic field, LCFS, seed grid, integration, device, and plots
in `input_files/sol_trace_inputs.example.json` or an ignored working copy:

```bash
illiad-sol-trace --inputs input_files/sol_trace_inputs.example.json
```

`SOLTracer` samples exterior seed points, traces both field directions until
the wall or configured length limit, and captures crossings at regular
toroidal planes. The tracer continuously appends packed records under
`raw_crossings/`, publishes its manifest only after a successful trace, and
retains `plane_phi_deg.npy`, `fieldline_connection_length_m.npy`, seed,
directional, and wall-hit metadata. The reader also remains compatible with
the earlier monolithic NumPy representation.

Regularize those saved crossings onto the flux-compatible
`(phi, theta, rho)` mesh with:

```bash
illiad-sol-regularize --inputs input_files/sol_regularize_inputs.example.json
```

`SOLRegularizer` reads each toroidal plane through a bounded chunk interface,
averages finite positive samples at their nearest regular-grid nodes, and
fills unsampled exterior cells in seam-free poloidal `(x, z)` coordinates.
It writes `connection_length_field_m.npy` and its coordinate arrays for the
density and potential stages.

### 4. SOL density and potential

Build the density and normalized electrostatic-potential fields from the
linear interior profile, the regular SOL connection-length field, and saved
Poincare surfaces:

```bash
illiad-sol-density --inputs input_files/sol_density_inputs.example.json
illiad-sol-potential --inputs input_files/sol_potential_inputs.example.json
```

`SOLDensity` and `SOLPotential` preserve the float64
`(phi, theta, rho)` scalar-field and coordinate-file contract used by
`FluxGradientor`. Both models anchor at the LCFS, bridge the unsampled
LCFS-to-SOL interval, integrate the connection-length-dependent attenuation
to the wall, and can produce contour and midplane diagnostics.

Their official defaults consume `DEFAULT/data/SOLTrace_RegularGrid` together
with `DEFAULT/data/LCFS19/nField_LCFS19alpha1p0.npy`. Before constructing any
planes, both analyses verify the complete regular-grid convention, every
selected Poincare LCFS plane, the vessel boundary, and any propagated trace
geometry metadata. Unless explicitly configured, `L_PARALLEL_0_M` comes from
the SOL trace-length metadata when available and otherwise falls back to the
Poincare spin count for legacy artifacts.

### 5. Run lithium ion transport

Use the same `ANALYSIS.NAME` and `ANALYSIS.PROFILE` as the completed magnetic and
flux-profile stages. Choose `ANALYSIS.RUN` for this transport run.

```bash
illiad-boris --inputs input_files/v2_ion_transport.example.json
```

Boris applies the requested shell offsets to the profile-selected LCFS by default.
To launch from another surface, set `SAMPLING.LAUNCH_SURFACE_INDEX` to a zero-based
index in the magnetic manifest's `results.AVAILABLE_SURFACE_INDICES`. Runs with
different launch surfaces can reuse the same flux profile and electric field.
Particles have Maxwellian speeds and cosine-weighted directions about
the local physical electric field, with the geometric normal as fallback.
The Cartesian input is **−∇ψ in 1/m**, including for external overrides.
The signed plasma potential in volts multiplies this field once. Supply the
potential directly or let the resolver calculate it from electron temperature
and background properties.

Both collision families default to disabled. Ion-neutral models use the gas
density. Ion-ion models additionally require a normalized density field and
its density amplitude. Plasma fields must span the full torus on the magnetic
mesh nodes. PyTorch uses CUDA when available and otherwise runs on CPU.
See the [transport I/O contract](docs/IO_ARCHITECTURE.md#ion-transport) for grid
definitions, tracking times and output arrays.

## Outputs and Reproducibility

Each v2 stage has its own `manifest.json`, `data/`, `plots/` and `logs/`.
Transport publishes under `output/<NAME>/profiles/<PROFILE>/transport/<RUN>/`.
Read the completed manifest for effective settings, impact counts and product
filenames. Use `--rerun` to archive and replace an existing leaf stage.
Retain the input JSON, package version, dependency environment and provenance
of separately distributed fields with each scientific result.

## Contributing and Support

Bug reports, enhancement requests, and support questions are welcome through
[GitHub Issues](https://github.com/lcpp-org/illiad/issues). See
[CONTRIBUTING.md](CONTRIBUTING.md) for the contribution workflow and guidance
on pull requests.

## License

ILLIAD is licensed under the GNU General Public License, version 3.0 only
(`GPL-3.0-only`). See [LICENSE](LICENSE) for the full terms.
