# ILLIAD

> **Development status · v2.0 alpha (`v2.0.0-alpha.1`).** ILLIAD is undergoing
> verification, validation and documentation improvements in preparation for a
> Journal of Open Source Software (JOSS) submission.

**ILLIAD** (**IL**linois **L**agrangian **I**on **A**dvection and **D**eposition) is
a Python framework for modeling magnetic topology, trace impurity-ion transport
and wall deposition in stellarator plasmas and their scrape-off layer (SOL).

The code was developed for lithium evaporation experiments in the HIDRA
stellarator at the University of Illinois Urbana-Champaign. ILLIAD connects
reconstructed HIDRA fields to kinetic particle tracing so wall-deposition
patterns can be compared with magnetic topology, background-plasma models,
and lithium ion dynamics.

[Installation](#requirements-and-installation) · [Quick start](#quick-start) · [GitHub Issues](https://github.com/lcpp-org/illiad/issues)

<details>

<summary><strong>Architecture and capabilities</strong></summary>

Native NVIDIA Warp kernels run Biot–Savart field solving, SOL field-line
tracing, Boris ion pushing, collisions and particle plane-crossing
accumulation on CPU or NVIDIA CUDA devices. Adaptive Poincaré integration
and flux-profile reconstruction and interpolation use NumPy and SciPy on
the CPU. See the [public API](docs/PUBLIC_API.md) and [changelog](CHANGELOG.md)
for the release interfaces and history. The
[`pytorch-pre-warp` tag](https://github.com/lcpp-org/illiad/tree/pytorch-pre-warp)
preserves the historical PyTorch implementation.

### Capabilities

- Reconstruct HIDRA vacuum magnetic fields from coil geometry with
  Biot-Savart integration and fitted field corrections.
- Trace field lines, generate Poincaré sections, identify the last closed flux
  surface (LCFS), and diagnose low-order island chains from measured
  rotational transform.
- Integrate toroidal flux and interpolate normalized interior profiles with
  independent 2-D or periodically wrapped local 3-D RBF fits. Reconstruct
  straight-line magnetic coordinates on closed surfaces with
  `FLUX.STRAIGHT_ANGLE`.
- Trace open SOL field lines with the Python API in `illiad.sol.tracer` and
  regularize saved crossings onto the scalar-field mesh with
  `illiad.sol.regularizer`.
- Generate a Cartesian electric field from either a newly interpolated flux
  profile or an existing regular scalar field.
- Advance a selected test-ion species with a Boris-Buneman full-orbit pusher, optional
  ion-neutral and ion-ion collisions, wall termination, trace capture, and
  deposition diagnostics. Set `PLANE_CROSSINGS.PHI_DEG` in the transport
  input to save time-binned, directional particle crossing histograms.
- Inspect completed ion trajectories interactively or export PNG and MP4 with
  the optional fastplotlib viewer. The source checkout includes scripts for
  visualizing [straight-angle grids](misc_scripts/plot_straight_angle_wireframe_3d.py)
  and [particle plane crossings](misc_scripts/animate_plane_crossings.py).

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

</details>

<details>

<summary><strong>Repository layout</strong></summary>

- `illiad/cli.py` handles both `illiad` and `python -m illiad`.
- `illiad/sol/`: numerical routines for SOL tracing, connection-length regularization,
  density and potential profiles, and LCFS geometry.
- `illiad/flux/`: flux calculation, interpolation, and gradient analyses.
- `illiad/mesh/`: NumPy-backed `Mesh` and native Warp grids.
- `illiad/fieldsolver.py`: Biot–Savart field calculation from coil geometry.
- `illiad/`: Poincare, Boris, collision, particle, and plotting code.
- `misc_scripts/`: source-only research and plotting scripts. They are not
  installed and are not public API.
- `input_files/*.example.json`: tracked configuration templates.
- `input_files/`: tracked reference inputs plus ignored local JSON overrides
  and generated scientific data.
- `output/`: generated logs, arrays, and plots.

Release artifact contents are summarized in
[`docs/RELEASE_CONTENTS.md`](docs/RELEASE_CONTENTS.md).

</details>

<a name="requirements-and-installation"></a>

<details>

<summary><strong>Requirements and installation</strong></summary>

Use Python 3.11 or newer. The CPU CI matrix targets Python 3.11 and 3.14 on
Linux and Windows. A standard installation brings in NumPy, SciPy,
Matplotlib, tqdm and `warp-lang>=1.20`. CPU execution needs no GPU or CUDA
Toolkit.

Clone the current `main` branch or use `--branch v2.0.0-alpha.1` once the
alpha tag is available. Keep the checkout to run the bundled inputs.

### Linux / WSL

```bash
git clone --branch main https://github.com/lcpp-org/illiad.git
cd illiad
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

### Native Windows (PowerShell)

```powershell
git clone --branch main https://github.com/lcpp-org/illiad.git
cd illiad
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install .
```

Use `py -m venv .venv` if the Python launcher selects a compatible interpreter.
If PowerShell blocks activation, run the following in the current session and
retry activation.

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
```

You can also run the virtual environment's Python directly without activation,
for example `.\.venv\Scripts\python.exe -m pip install .`.

### NVIDIA GPU

Use the same installation with a supported NVIDIA GPU and a compatible driver.
The default Warp 1.20 PyPI wheels for Linux and Windows x86-64 require a
Turing-class GPU or newer and an R580-series driver or newer for CUDA. For
CUDA 12 compatibility and other platforms, consult the
[Warp installation guide](https://nvidia.github.io/warp/v1.20/user_guide/installation.html).
With the environment active, verify that Warp sees a CUDA device.

```bash
nvidia-smi
python -c "import warp as wp; print(wp.get_devices())"
```

Warp workflows use the available default device. To run them on CPU on a
CUDA-equipped host, set `CUDA_VISIBLE_DEVICES=-1` before starting the commands.

### Illinois Campus Cluster

On the University of Illinois Campus Cluster, Python 3.13.2 virtual environment
setup and package installation were verified on a login node. CUDA execution
on a GPU compute node remains unverified. Keep the checkout and production
environment on persistent project storage because scratch storage can be purged.
If `type -a python` lists a shell alias first, remove it with `unalias python`
before creating the environment. From the checkout, load the cluster's Python module.

```bash
module load python/3.13.2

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
python -m pip install .
```

Load the same modules, apply the same environment variable settings, and
activate the existing virtual environment in each Slurm batch job. For CUDA,
run the checks below in a GPU allocation. CUDA availability is unnecessary on
the login node. On the allocated node, Warp should list the visible GPU.

```bash
nvidia-smi
python -c 'import warp as wp; print(wp.get_devices())'
```

### Installation options and verification

Run the install command from the repository root. A standard installation
(`python -m pip install .`) provides the numerical commands and static figures.
For development, `python -m pip install -e .` uses the checkout directly, so
source edits and `git pull` take effect without leaving stale installed modules.
Dependency or entry-point changes may still require reinstallation. After
updating a standard installation, repeat its install command with the same extras.

```bash
python -m pip install ".[test]"               # pytest
python -m pip install ".[viewer]"             # interactive playback and PNG export
python -m pip install ".[viewer,export]"      # playback, PNG and MP4 export
python -m pip install -e ".[test,viewer,export]"  # all development and visualization extras
```

Fastplotlib requires a usable WGPU adapter. PNG and MP4 use an offscreen
canvas and can run without a desktop session when the graphics driver
supports offscreen rendering. Specialized research scripts under `misc_scripts/`
may need separately installed dependencies such as pandas or gmsh.

With the virtual environment active, check dependencies and Warp devices. Run
pytest from the repository root if you installed the `test` extra.

```bash
python -m pip check
python -c "import warp as wp; print(wp.get_devices())"
python -m pytest
```

See the [contributor guide](CONTRIBUTING.md#running-the-tests) for testing a
standard installation outside the checkout. For scientific calculations, use
the [input templates](input_files/) and [analysis workflow examples](#analysis-workflow).

</details>

<a name="quick-start"></a>

<details>

<summary><strong>Quick start</strong></summary>

Run the existing CPU smoke input from the root of a fresh source checkout or
an extracted source distribution. On Linux or WSL, the following command
forces CPU execution. In PowerShell, set `$env:CUDA_VISIBLE_DEVICES = "-1"`,
then run the same `illiad fieldsolver` command.

```bash
CUDA_VISIBLE_DEVICES=-1 illiad fieldsolver input_files/v2_fieldsolver_smoke.example.json
```

The smoke input generates three small NPY arrays under `output/HIDRA/smoke/data/`
and one `manifest.json` in the `smoke` directory.

The following four commands run the configured HIDRA example from coil
geometry through ion transport. The first command generates the production
basis in `output/HIDRA/standard/` used by the subsequent commands. These inputs can
require substantial compute time and memory, particularly on CPU.

```bash
illiad fieldsolver input_files/v2_fieldsolver.example.json
illiad poincare input_files/v2_poincare.example.json
illiad flux-profile input_files/v2_flux_profile.example.json
illiad boris input_files/v2_ion_transport.example.json
```

Installation provides the `illiad` command. The source checkout or distribution supplies
the coil geometry and templates. Before customizing a template, copy it to the
same directory without `.example`.

```bash
cp input_files/v2_poincare.example.json input_files/poincare_inputs.json
illiad poincare input_files/poincare_inputs.json
```

Use `illiad --help`, `illiad poincare --help` or `illiad --version` to inspect
the installation. You can replace `illiad` with `python -m illiad` in any command.

```bash
python -m illiad poincare input_files/poincare_inputs.json
```

### Run the same workflow from Python

The functions accept strings or `pathlib.Path` objects. Keep the calls under
the main guard so multiprocessing workers can safely import the script.

```python
from pathlib import Path
import illiad

if __name__ == "__main__":
    inputs = Path("input_files")
    illiad.fieldsolve(inputs / "v2_fieldsolver.example.json")
    magnetic = illiad.poincare(inputs / "v2_poincare.example.json")
    profile = illiad.flux_profile(inputs / "v2_flux_profile.example.json")
    transport = illiad.boris(inputs / "v2_ion_transport.example.json")
    print(transport["N_WALL_IMPACTS"])
```

Both interfaces resolve relative paths from the working directory. Run the
example once in a fresh workspace. Each basis name is immutable.
The three analysis stages return their published results dictionaries and
reject existing targets by default. To archive and replace a leaf stage,
use `--rerun` or pass `rerun=True` in Python.

See [`docs/PUBLIC_API.md`](docs/PUBLIC_API.md) for command and configuration
contracts and [`docs/PUBLIC_NAMESPACE.md`](docs/PUBLIC_NAMESPACE.md) for
public imports.

To query the assembled magnetic field in Python before running Poincaré
analysis, see the [field interrogation example](docs/PUBLIC_API.md#magnetic-field-interrogation).

</details>

<a name="analysis-workflow"></a>

<details>

<summary><strong>Analysis workflow</strong></summary>

### 1. Generate a named magnetic basis

**Schema 3 is a breaking change.** Use the current JSON templates and a
fresh output root. Existing trees stay in place. Generate the basis from
coils before running its descendants.

Each input names `ANALYSIS.MACHINE` (`HIDRA`) and `ANALYSIS.BASIS`
(`standard` in the production example). The machine groups named bases.
`illiad fieldsolver` records the fixed geometry, mesh and coil provenance
in one manifest and writes `tor.npy`, `hel.npy` and `vert.npy` under
`output/HIDRA/standard/data/` at +1000 A in this example.

Keep the same basis for scans of operating currents. Give each magnetic
configuration a distinct `ANALYSIS.BFIELD`. For a new mesh, coil alignment
or reference current, generate a new basis with a different name.
Fieldsolver has no rerun option. See the [hierarchy and mesh study example](docs/IO_ARCHITECTURE.md#stage-directories).

### 2. Trace Poincaré surfaces

The example uses the `standard` basis with zero vertical operating current.
Copy the example before changing run-specific values.

```bash
illiad poincare input_files/v2_poincare.example.json
```

The tracer follows the field for exactly `SPINS` toroidal revolutions or
until it reaches the vessel. Set `DOUBLE_LINE=true` to trace the same limit
in reverse as well. Geometric φ increases clockwise when viewed from above.
The toroidal field must keep one sign and stay away from zero. The solver
interpolates precomputed angular derivatives trilinearly. Its maximum step
defaults to one magnetic mesh interval in φ, independent of `NPLANES`.
Set `INTEGRATION.MAX_STEP_RAD` to override it in radians.

The command writes indexed NumPy planes, plots, a log and a manifest to
`output/<MACHINE>/<BASIS>/magnetic/<BFIELD>/` by default. The manifest records the available
launch surfaces and detected LCFS. See the
[magnetic stage contract](docs/IO_ARCHITECTURE.md#running-and-reading-a-magnetic-stage).

Parallel CPU tracing uses Python's `spawn` start method. In Python scripts,
call the parallel workflow under an `if __name__ == "__main__":` guard.
Use one worker for interactive sessions. Workers share read-only mappings
of the two derivative arrays in the system temporary directory (`TMPDIR`
can override it on Linux).

Set operating currents in kA and choose each coil's unsigned gain and polarity
independently. The vertical basis is optional at zero vertical current.
The solver manifest supplies each signed reference current in amperes. Enabling
`ENABLE_ERRFIELD` supplies the measured HIDRA gains and the uniform
laboratory-frame Cartesian error vector as defaults. A horizontal error
component breaks the physical field's sector symmetry. The coil bases still
use the stored sector. [Magnetic inputs and basis metadata](docs/IO_ARCHITECTURE.md#magnetic-analysis)

### 3. Reconstruct a profile and generate fields

Use the same `ANALYSIS.BFIELD` as the completed magnetic stage. Give the profile
its own `ANALYSIS.PROFILE`, for example `LCFS32_alpha1` for surface 32 with
`INTERPOLATION.ALPHA=1`.

```bash
illiad flux-profile input_files/v2_flux_profile.example.json
```

The default `FLUX.PRODUCT="fields"` saves the reconstructed surface flux,
interpolated normalized flux, dimensionless profile shape ψ and Cartesian
field −∇ψ in m⁻¹. Supplying a potential in volts with
`GRADIENT.INPUT_FIELD_UNITS="volts"` produces a physical field in V/m.
Boris requires a separate normalized field in that case.
Set `FLUX.PRODUCT="reconstruction"` and omit `INTERPOLATION` and `GRADIENT`
to save just the surface products. Straight-angle coordinates and plots are
enabled by default. Set `FLUX.STRAIGHT_ANGLE=false` and
`FLUX.PLOT_STRAIGHT_ANGLE=false` to disable them, or disable only the plot flag
to save numerical coordinates without their plots. Set `FLUX.LCFS_INDEX` to any available
launch index, or use `null` to accept the detected LCFS.

Results, figures, and logs appear under `profiles/<PROFILE>/`
inside the magnetic stage.
Use the completed manifest to locate the arrays. See the [profile contract](docs/IO_ARCHITECTURE.md#flux-profile)
for array layouts, alpha scans, voltage scaling, and supplied potentials.

### 4. Run ion transport

Use the same `ANALYSIS.BFIELD` and `ANALYSIS.PROFILE` as the completed magnetic and
flux-profile stages. For a voltage scan, reuse one normalized profile and
give each `PLASMA.PLASMA_POTENTIAL` value a distinct `ANALYSIS.RUN`,
such as `Li_Vp40` or `Li_Vp80`.

```bash
illiad boris input_files/v2_ion_transport.example.json
```

Boris applies the requested shell offsets to the profile-selected LCFS by default.
To launch from another surface, set `SAMPLING.LAUNCH_SURFACE_INDEX` to a zero-based
index in the magnetic manifest's `results.AVAILABLE_SURFACE_INDICES`. Runs with
different launch surfaces can reuse the same flux profile and electric field.
Particles have Maxwellian speeds and cosine-weighted directions about
the local physical electric field, with the geometric normal as fallback.
The Cartesian input is **−∇ψ in 1/m**, including for external overrides.
Boris multiplies this field once by the signed plasma potential in volts. The
default for a singly charged background is 25 V. Supply another potential directly
or omit `PLASMA.PLASMA_POTENTIAL` and specify `PLASMA.ELECTRON_TEMP_EV` or
`PLASMA.ION_ELECTRON_SAT_CURRENT_RATIO` to calculate it from electron temperature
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
Choose `INTEGRATION.DT` to resolve both gyromotion and collisions. Warp
uses CUDA when available and otherwise runs on CPU.
See the [transport I/O contract](docs/IO_ARCHITECTURE.md#ion-transport) for grid
definitions, tracking times and output arrays.

### View completed ion trajectories

```python
from illiad.stages import StagePaths
from illiad.visualization import animate_ions

run = StagePaths("HIDRA", "standard", "EXAMPLE_BFIELD", "EXAMPLE_PROFILE", "typ-001")
animate_ions(run)
animate_ions(run, history="path", frame_stride=2, fps=60,
             resolution=(1920, 1080), output="IonTraceAnim.mp4")
```

Use the completed run's actual stage identifiers and, if applicable,
`output_root`. The [runnable example](misc_scripts/animate_ions.py) is in the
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
python misc_scripts/animate_ions.py EXAMPLE_BFIELD EXAMPLE_PROFILE typ-001
python misc_scripts/animate_ions.py EXAMPLE_BFIELD EXAMPLE_PROFILE typ-001 --output IonTraceAnim.mp4
```

The default playback rate is 60 FPS. MP4 export defaults to 3840 × 2160 at
120 FPS and also requires the export extra. Use `--help` for overrides.

</details>

<details>

<summary><strong>Outputs and reproducibility</strong></summary>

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
The magnetic stage saves `data/toroidal_turns.npy` in launch order and marks
the detected LCFS in `plots/toroidalTurns.png`. Turns include partial turns
at the wall and sum both directions for double lines.
See the [magnetic stage settings](docs/IO_ARCHITECTURE.md#magnetic-analysis).
Transport publishes under `transport/<RUN>/` inside the profile stage.
Read the completed manifest for effective settings, impact counts and product
filenames. Use `--rerun` to archive and replace an existing leaf stage.
Retain the input JSON, package version, dependency environment and provenance
of separately distributed fields with each scientific result.

</details>

<details>

<summary><strong>Known limitations</strong></summary>

- Test ions move through prescribed fields and background plasma. Density and
  potential come from a reconstructed or supplied profile, and the collision
  modules use prescribed stationary neutral and Maxwellian ion backgrounds.
  Transport does not evolve the plasma or feed ion losses back into it.
- The downstream workflows use HIDRA's circular toroidal wall and five-period
  magnetic-basis convention. Wall impacts and port overlays use this
  idealized vessel model. The port outlines are visualization aids.
- Scientific verification and validation continue during the alpha. See the
  [release contents](docs/RELEASE_CONTENTS.md#data-policy) for the status of
  bundled research inputs.

</details>

<details>

<summary><strong>Contributing and support</strong></summary>

We invite external researchers to run the examples, try their own inputs and
report results, bugs or documentation gaps. Include the ILLIAD version,
platform, Warp device and a minimal reproducer when possible.
[GitHub Issues](https://github.com/lcpp-org/illiad/issues)

See the [contributor guide](CONTRIBUTING.md) for the contribution workflow and pull request guidance.

</details>

## Citation

For the original HIDRA application, cite Gula et al. (2026),
*Kinetic modeling of lithium impurity transport in the HIDRA stellarator
during controlled lithium evaporation*, Nuclear Fusion 66, 126035.
[Article](https://doi.org/10.1088/1741-4326/aea4c5)

## License

ILLIAD is licensed under the GNU General Public License, version 3.0 only
(`GPL-3.0-only`). See [LICENSE](LICENSE) for the full terms.
