# ILLIAD

**Illinois Lagrangian Ion Advection and Deposition**

ILLIAD is a Python framework for modeling magnetic topology, trace impurity-ion transport and wall deposition in stellarator plasmas and their scrape-off layer (SOL).

The code was developed for lithium evaporation experiments in the HIDRA stellarator at the University of Illinois Urbana-Champaign. ILLIAD connects reconstructed HIDRA fields to kinetic particle tracing so wall-deposition patterns can be compared with magnetic topology, background-plasma models, and lithium ion dynamics.

[Install](#requirements-and-installation) · [Quick start](#quick-start) ·
[JSON inputs and commands](docs/INPUTS.md) · [Python API](docs/PUBLIC_API.md)

**v2.0 alpha** · Scientific verification and validation are ongoing.

## Requirements and installation

You need **Python 3.11 or newer** and **Git**. All stages run on CPU.
An NVIDIA GPU can accelerate field generation and ion transport.

```bash
git clone https://github.com/lcpp-org/illiad.git
cd illiad
```

Choose your environment and run the commands below.

### Linux or WSL

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install .
```

[Windows troubleshooting](docs/INSTALLATION.md#windows-powershell) ·
[GPU setup](docs/INSTALLATION.md#cpu-and-nvidia-gpu) ·
[Illinois Campus Cluster](docs/INSTALLATION.md#illinois-campus-cluster)

## Quick start

From the `illiad` directory, generate the basis files for HIDRA’s magnetic
field. This calculation can take considerable time on CPU.

```bash
python -m illiad fieldsolver input_files/v2_fieldsolver.example.json
```

The solver writes the toroidal, helical and vertical coil fields to
`output/HIDRA/standard/data/` as `tor.npy`, `hel.npy` and `vert.npy`.

## Analysis workflow

With the [Quick start](#quick-start) basis in place, run these commands in
order. For a Poincaré plot, stop after the first command.

```bash
illiad poincare input_files/v2_poincare.example.json
illiad flux-profile input_files/v2_flux_profile.example.json
illiad boris input_files/v2_ion_transport.example.json
```

If your shell cannot launch `illiad`, use `python -m illiad` instead.

| Stage | What you get |
| --- | --- |
| [fieldsolver](docs/INPUTS.md#fieldsolver) | Magnetic fields for the toroidal, helical and vertical coils |
| [poincare](docs/INPUTS.md#poincare) | Field-line crossings and an estimate of the last closed flux surface |
| [flux-profile](docs/INPUTS.md#flux-profile) | Reconstructed flux surfaces and electric field per volt |
| [boris](docs/INPUTS.md#boris) | Ion trajectories, residence times and wall deposition |

Find the first Poincaré plot in
`output/HIDRA/standard/magnetic/EXAMPLE_BFIELD/plots/poincare/poincare_0000.png`.

## Working with your own inputs

Copy an [example JSON file](input_files/) and edit the copy. For a voltage
scan, change `PLASMA.PLASMA_POTENTIAL` and give each case a unique
`ANALYSIS.RUN`. Rerun only `boris` for each case.

- [JSON inputs and commands](docs/INPUTS.md) lists defaults, units and options omitted from the examples.
- [Output files and reruns](docs/IO_ARCHITECTURE.md) explains where results go and which stages you can reuse.
- [Python API](docs/PUBLIC_API.md) shows how to run a case, plot results and animate trajectories.
- [Numerical methods](docs/NUMERICS.md) describes the physical assumptions and algorithms.

## Contributing and support

[Report an issue](https://github.com/lcpp-org/illiad/issues) ·
[Contributing guide](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

## Citation

Gula et al. (2026). [Kinetic modeling of lithium impurity transport in the HIDRA stellarator during controlled lithium evaporation](https://doi.org/10.1088/1741-4326/aea4c5).
*Nuclear Fusion* **66**, 126035.

## License

[GNU General Public License v3.0 only](LICENSE)
