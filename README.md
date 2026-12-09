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
  functions in `illiad.sol.tracer`, retaining compact plane-sorted crossing data, and regularize
  saved crossings onto the package-standard scalar-field mesh.
- Generate a Cartesian electric field from either a newly interpolated flux
  profile or an existing regular scalar field.
- Advance a selected test-ion species with a Boris-Buneman full-orbit pusher, optional
  ion-neutral and ion-ion collisions, wall termination, trace capture, and
  deposition diagnostics.
- Inspect completed ion trajectories interactively or export PNG and MP4 with
  the optional fastplotlib viewer.

## Repository Layout

- `illiad/cli/`: adapters behind the installed commands.
- `illiad/sol/`: numerical routines for SOL tracing, connection-length regularization,
  density and potential profiles, and LCFS geometry.
- `illiad/flux/`: flux calculation, interpolation, and gradient analyses.
- `illiad/mesh/`: NumPy-backed `Mesh` and PyTorch-backed `TorchMesh` classes.
- `illiad/fieldsolver.py`: Biot–Savart field calculation from coil geometry.
- `illiad/`: Poincare, Boris, collision, particle, and plotting code.
- `misc_scripts/`: source-only research and plotting scripts. They are not
  installed and are not public API.

- `input_files/*.example.json`: tracked configuration templates.
- `input_files/`: tracked reference inputs plus ignored local JSON overrides
  and generated scientific data.
- `output/`: generated logs, arrays, and plots.
- `examples/animate_ions.py`: Python example for playback and movie export.

Release artifact contents are summarized in
[`docs/RELEASE_CONTENTS.md`](docs/RELEASE_CONTENTS.md).

## Requirements and Installation

Python 3.13 with PyTorch 2.11.0 is the recommended, tested environment.
Both the CPU and CUDA 12.8 PyTorch builds were tested. The minimum package
requirements are Python 3.11 and PyTorch 2.0.

Clone the v2.0 release branch and create a virtual environment in the checkout.

```bash
git clone --branch release/2.0 https://github.com/lcpp-org/illiad.git
cd illiad
python3.13 -m venv .venv
source .venv/bin/activate
```

Install one PyTorch build. For CPU-only runs, use the CPU build.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
```

For a supported NVIDIA GPU with a compatible driver, use the CUDA 12.8 build.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0
```

The prebuilt CUDA distribution supplies its runtime libraries. A separately
installed CUDA toolkit is generally unnecessary.

Install ILLIAD from the repository root. The base installation provides the
numerical commands and static figures.

```bash
python -m pip install .
```

To install ILLIAD with optional dependencies, choose the corresponding command.

```bash
python -m pip install ".[test]"          # pytest
python -m pip install ".[viewer]"        # interactive playback and PNG export
python -m pip install ".[viewer,export]" # playback, PNG and MP4 export
```

Fastplotlib requires a usable WGPU adapter. PNG and MP4 use an offscreen
canvas and can run without a desktop session when the graphics driver
supports offscreen rendering.

Specialized research scripts under `misc_scripts/` may need separately
installed dependencies such as pandas or gmsh.

### HPC installation

On the University of Illinois Campus Cluster, Python 3.13.2 virtual environment
setup and package installation were verified on a login node. CUDA execution
on a GPU compute node remains unverified. Keep the checkout and production
environment on persistent project storage because scratch storage can be purged.
If `type -a python` lists a shell alias first, remove it with `unalias python`
before creating the environment. From the checkout, load the cluster's default
Python and CUDA modules.

```bash
module load python/3.13.2
module load cuda/12.8

unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1

python -m venv .venv
source .venv/bin/activate
```

The setup clears inherited `PYTHONPATH` entries that can introduce packages
from unrelated Python installations. Before installing packages, check that
Python and pip point to `.venv` and Python reports version 3.13.2.

```bash
type -a python
python --version
python -m pip --version
```

Continue with the PyTorch and ILLIAD installation commands above.

Load the same modules, apply the same environment variable settings, and
activate the existing virtual environment in each Slurm batch job. For CUDA,
run the checks below in a GPU allocation. CUDA availability is unnecessary on
the login node. On the allocated node, the CUDA build should report runtime
version `12.8` and availability `True`.

```bash
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

### Verify the installation

From the repository root with the virtual environment active, run the checks
in the parent directory so the version check imports the installed package.

```bash
(
    cd ..
    python -m pip check
    python -c 'import illiad; print(illiad.__version__)'
    illiad-fieldsolver --help
    illiad-poincare --help
    illiad-flux-profile --help
    illiad-boris --help
)
```

For scientific calculations, use the [input templates](input_files/) and the
[analysis workflow examples](#analysis-workflow).

### Update an existing installation

From the source checkout, activate the existing environment, update the branch,
and reinstall ILLIAD.

```bash
source .venv/bin/activate
git pull --ff-only
python -m pip install .
python -m pip check
```

If you use extras, repeat the corresponding install command above in place of
`python -m pip install .`. Pip keeps the installed PyTorch build as long as it
satisfies the package requirements. See the [contributor guide](CONTRIBUTING.md#running-the-tests)
for development setup and tests.

## Commands

Installing ILLIAD provides the following `illiad-*` commands. Each accepts
nested JSON inputs.

```bash
illiad-fieldsolver --inputs input_files/v2_fieldsolver.example.json
illiad-poincare --inputs input_files/v2_magnetic.example.json
illiad-flux-profile --inputs input_files/v2_flux_profile.example.json
illiad-boris --inputs input_files/v2_ion_transport.example.json
```

Run this sequence from a source checkout or an extracted source distribution.
Installation provides the commands. The source distribution provides the
coil geometry and templates. Before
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

Relative input and output paths resolve from the process working directory.
Existing completed v2 stages can be reused with the nested
inputs. The preferred Python imports include:

```python
from illiad.config import resolve_config
from illiad.stages import StagePaths
from illiad.mesh import Mesh, TorchMesh, load_field
from illiad.flux import FluxCalculator, FluxInterpolator, FluxGradientor
from illiad.sol.tracer import trace_connection_length_volume
```

See [`docs/PUBLIC_API.md`](docs/PUBLIC_API.md) for command and configuration
contracts and [`docs/PUBLIC_NAMESPACE.md`](docs/PUBLIC_NAMESPACE.md) for
public imports.

To query the assembled magnetic field in Python before running Poincaré
analysis, see the [field interrogation example](docs/PUBLIC_API.md#magnetic-field-interrogation).

## Analysis Workflow

### Prepare magnetic basis fields

`illiad-fieldsolver` generates separate toroidal, helical, and vertical HIDRA
reference fields at +1000 A from `input_files/coils.wega_with_VFCoils`. The
production template writes three NPY arrays and their matching JSON sidecars
to `basis/hidra/`. Run it once and reuse those files across analyses. Use the
smoke template to check an installation using a smaller grid.

```bash
illiad-fieldsolver input_files/v2_fieldsolver_smoke.example.json
```

The smoke template writes to `basis/hidra_smoke/`. Its resolution is suitable
for checking the workflow. The solver refuses to replace any existing NPY
or JSON output. Keep both files immutable once an analysis uses them. See the
[field generation contract](docs/IO_ARCHITECTURE.md#magnetic-basis-generation)
for signed currents, clockwise coil offsets, mesh conventions and provenance.

### 1. Trace Poincare surfaces

The example uses the three production references in `basis/hidra/`, with zero
vertical operating current. Copy the example before changing run-specific
values.

```bash
illiad-poincare --inputs input_files/v2_magnetic.example.json
```

The v2 command writes indexed NumPy planes, plots, a log and a manifest to
`output/<ANALYSIS.NAME>/` by default. The manifest records the available
launch surfaces and detected LCFS. See the
[magnetic stage contract](docs/IO_ARCHITECTURE.md#running-and-reading-a-magnetic-stage).

Parallel CPU tracing uses Python's `spawn` start method. In Python scripts,
call the parallel workflow under an `if __name__ == "__main__":` guard and
define any custom field or event objects in importable modules. Use one worker
for interactive sessions. Parallel tracing writes one temporary copy of the
assembled field to the system temporary directory (`TMPDIR` can override it
on Linux).

Set operating currents in kA and choose each coil's unsigned gain and polarity
independently. The vertical basis is optional at zero vertical current. Bare
NPY bases use the positive 1000 A reference convention. A JSON sidecar can
declare a different signed reference current in amperes. Enabling
`ENABLE_ERRFIELD` supplies the measured HIDRA gains and the uniform
laboratory-frame Cartesian error vector as defaults. A horizontal error
component breaks the physical field's sector symmetry. The coil bases still
use the stored sector. [Magnetic inputs and basis metadata](docs/IO_ARCHITECTURE.md#magnetic-analysis)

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
Use the completed manifest to locate the arrays. See the [profile contract](docs/IO_ARCHITECTURE.md#flux-profile)
for array layouts, alpha scans, voltage scaling, and supplied potentials.

### 3. Run ion transport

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

Both collision families default to disabled. To enable both in the example,
set `"COLLISIONS": {"ION_NEUTRAL": "langevin", "ION_ION": "fokker_planck"}`.
Use `null` for either family to disable it independently. Langevin uses the
neutral gas density, mass and temperature in an approximate relaxation model
with a constant cross-section. Fokker–Planck uses a Maxwellian ion bath with
an independent `PLASMA.BACKGROUND_ION_TEMP_EV` and a fixed Coulomb logarithm
of 10. It requires a normalized density field. The loader multiplies that field
by `PLASMA.ELECTRON_DENSITY / PLASMA.BACKGROUND_ION_CHARGE_NUM` to obtain
background ion density. Coulomb diffusion is finite and isotropic for a
particle comoving with the bath.

One test species and one background species are used per run. Set
`ION.SPECIES` and `ION.CHARGE_NUM` independently, and specify the launch
temperature with `ION.INITIAL_TEMP_EV`. The existing mass table supplies each
mass unless overridden by `ION.MASS_AMU` or `PLASMA.BACKGROUND_MASS_AMU`.
Background charge states above one require an explicit `PLASMA.PLASMA_POTENTIAL`.

Plasma fields span the full torus on the magnetic mesh nodes. Each enabled collision operator runs once
per timestep between the two frequency-corrected magnetic half-rotations.
Choose `INTEGRATION.DT` to resolve both gyromotion and collisions. PyTorch
uses CUDA when available and otherwise runs on CPU.
See the [transport I/O contract](docs/IO_ARCHITECTURE.md#ion-transport) for grid
definitions, tracking times and output arrays.

### View completed ion trajectories

```python
from illiad.stages import StagePaths
from illiad.visualization import animate_ions

run = StagePaths("EXAMPLE_BFIELD", "EXAMPLE_PROFILE", "trace-001")
animate_ions(run)
animate_ions(run, history="path", frame_stride=2, fps=60,
             resolution=(1920, 1080), output="IonTraceAnim.mp4")
```

Use the completed run's actual stage identifiers and, if applicable,
`output_root`. The [runnable example](examples/animate_ions.py) is in the
source distribution. See the [trajectory visualization API](docs/PUBLIC_API.md#trajectory-visualization)
for scalar colors, particle selection, and selected-frame PNG export.

Pass `show_deposition=True` to retain deposited markers at their stored
first-outside positions. Energy coloring uses the color for 0 eV as a
display convention. The pattern shows impacts from the selected tracked
particles and can differ from the quantitative wall-deposition histogram.
The Python API defaults to `show_deposition=False`.

The source checkout also includes [a research script](misc_scripts/animate_ions.py)
with UIUC energy coloring over 0–20 eV, up to 30,000 tracked particles,
and HIDRA orientation labels. The script enables deposition by default.
Use `--deposition` to enable it explicitly or `--no-deposition` to hide
markers after impact. Run it with ILLIAD and the viewer extra installed.

```bash
python misc_scripts/animate_ions.py MAGNETIC_ID PROFILE_ID TRANSPORT_ID
python misc_scripts/animate_ions.py MAGNETIC_ID PROFILE_ID TRANSPORT_ID --output IonTraceAnim.mp4
```

The default playback rate is 60 FPS. MP4 export defaults to 3840 × 2160 at
120 FPS and also requires the export extra. Use `--help` for overrides.

## Outputs and Reproducibility

Each v2 stage has its own `manifest.json`, `data/`, `plots/` and `logs/`.
Summary figures are saved directly in `plots/`. The magnetic stage groups
plane figures in `plots/poincare/`. Flux profile diagnostics go in
`plots/reconstruction/` and `plots/fields/` when enabled, and transport
groups launch and wall figures in `plots/launch/` and `plots/deposition/`.
Automated static figures use Matplotlib PNG output and run headlessly with
`MPLBACKEND=Agg`. Reuse the [static plotting functions](docs/PUBLIC_API.md#static-figures)
to build figures from numerical products and export PNG, PDF or SVG with
`Figure.savefig`. Custom Matplotlib figures can import the
[historical UIUC palette and colormap](docs/PUBLIC_API.md#uiuc-colors-for-matplotlib).
New magnetic runs save the plotted field-line lengths in
`data/connection_lengths.npy`, in metres and launch-surface order.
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
