# Installation options

Start with the [standard installation](../README.md#requirements-and-installation).
Run commands from the checkout root so relative paths to the coil file and
templates work. The [source distribution](RELEASE_CONTENTS.md) also includes
these inputs. A wheel alone installs the Python package and the `illiad` command.
For work predating the Warp migration, see the
[archived PyTorch implementation](https://github.com/lcpp-org/illiad/tree/pytorch-pre-warp).

## Check the environment

```bash
python -m pip check
python -m illiad --version
python -c "import warp as wp; print(wp.get_devices())"
```

The [smoke test](../README.md#quick-start) exercises the field solver on a
small mesh. If you already have a `smoke` basis, copy the smoke JSON and
change `ANALYSIS.BASIS` before running it again.

## Windows PowerShell

If the Python launcher selects a suitable version, `py -m venv .venv` also
works. If script execution blocks activation, use the virtual environment's
interpreter directly. This also works when Windows blocks `illiad.exe`.

```powershell
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -m illiad --help
.\.venv\Scripts\python.exe -m illiad fieldsolver input_files/v2_fieldsolver_smoke.example.json
```

## CPU and NVIDIA GPU

Warp runs the Biot–Savart solver, Boris integrator, collisions and particle
crossing tallies on CPU or CUDA. Poincaré tracing and profile reconstruction
use NumPy and SciPy on CPU. The standard install supports CPU execution
without a GPU or CUDA Toolkit.

For CUDA, check the [Warp 1.20 installation guide](https://nvidia.github.io/warp/v1.20/user_guide/installation.html)
or the [documentation for your installed version](https://nvidia.github.io/warp/). Run `nvidia-smi` and the device
check above on the host that will perform the calculation.

To force CPU execution for one command in Bash, use

```bash
CUDA_VISIBLE_DEVICES=-1 python -m illiad fieldsolver input_files/v2_fieldsolver_smoke.example.json
```

In PowerShell, set `$env:CUDA_VISIBLE_DEVICES = "-1"` before launching Python.
That setting persists in the current session. Open a new session to return
to your usual device settings.

## Optional packages

| Goal | Install from the repository root |
| --- | --- |
| Run the test suite | `python -m pip install ".[test]"` |
| Play trajectories or export PNG | `python -m pip install ".[viewer]"` |
| Also export MP4 | `python -m pip install ".[viewer,export]"` |
| Develop with all extras | `python -m pip install -e ".[test,viewer,export]"` |

After updating a standard installation, repeat the install command with the
same extras. Editable installations (`-e`) pick up Python source changes
directly. Reinstall after dependency or entry point changes.

The standard installation includes static Matplotlib figures. Set
`MPLBACKEND=Agg` for headless runs. The [trajectory viewer](PUBLIC_API.md#trajectory-visualization)
requires a usable WGPU adapter, including for offscreen export. The
[research scripts](../misc_scripts/) are checkout-only and some require
additional packages. See [running the tests](../CONTRIBUTING.md#running-the-tests)
for the CPU test procedure.

## Illinois Campus Cluster

The project verified installation on a login node with the Python 3.13.2
module. GPU execution on a compute node remains unverified. Keep the checkout
and environment on persistent project storage. Run the following from the
checkout on first setup.

```bash
module load python/3.13.2
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
type -a python
```

If a shell alias takes precedence, run `unalias python`. Then create the
environment and check that Python and pip both point into `.venv`.

```bash
python -m venv .venv
source .venv/bin/activate
type -a python
python --version
python -m pip --version
python -m pip install .
```

In each Slurm job, return to the checkout, load the same module, repeat the
`unset` and `export` commands and activate the existing environment. Run GPU
checks inside the allocation. Set [`INTEGRATION.NTHREADS`](INPUTS.md#field-line-integration)
to match the CPU allocation. Parallel traces share memory-mapped derivative
arrays in the system temporary directory. Use `TMPDIR` to select a filesystem
with adequate free space.
