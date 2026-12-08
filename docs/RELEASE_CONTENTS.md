# Release Contents

This file describes the intended public source distribution and installed
Python package. Release artifacts are narrower than the research working tree.

## Installed Distribution

The wheel contains:

- The `illiad` package, including `illiad.cli`, `illiad.flux`, `illiad.mesh`,
  `illiad.sol`, `illiad.workflows`, and the Poincare, Boris, collision, particle,
  utility and plotting modules, and `illiad.visualization` for trajectory
  playback and export.
- Distribution metadata, dependencies, the GPL-3.0-only license and four
  console commands, `illiad-fieldsolver`, `illiad-poincare`,
  `illiad-flux-profile` and `illiad-boris`.

`illiad-boris` runs the PyTorch selected-surface emitter workflow from
`illiad.workflows.transport` using completed v2 stages. Production field
arrays and run directories are supplied separately.
The core installation produces static workflow figures with Matplotlib on
headless systems. The fastplotlib viewer and FFmpeg export use optional extras.

The source distribution provides the example JSON files, documentation sources,
and reference inputs. For an installed wheel, supply the templates and coil
geometry from the source distribution to run `illiad-fieldsolver`. Installation
does not run basis generation.

## Source Distribution

The source archive includes:

- `README.md`, `CHANGELOG.md`, `LICENSE`, `pyproject.toml`, `MANIFEST.in`, and
  Markdown files under `docs/`.
- The three stage inputs, production and smoke `v2_fieldsolver*.example.json`
  inputs, the alternate nested magnetic
  input `poincare_inputs.example.json`.
- Python sources under `illiad/` and the playback and movie example
  `examples/animate_ions.py`.
- Small reference CSV files and `input_files/coils.wega_with_VFCoils`.

The wheel also contains the Biot–Savart solver and SOL numerical utilities.

## Excluded Content

- The complete `misc_scripts/` research-script directory.
- Retired `fastplotlib_tests` prototypes and their JSON and argument files.
- Local working JSON files under `input_files/`; only `*.example.json`
  templates are included.
- Generated analysis products under `output/` and basis pairs under `basis/`.
- Python/test caches, virtual environments, editor state, installers, object
  files, and cluster job/output files.
- Large generated scientific arrays such as `.npy`, `.npz`, `.h5`, and
  `.hdf5` inputs.
- Figures, videos, logs, spreadsheets, and PDF model/manuscript files.
- Large diagnostic or measurement directories such as
  `input_files/RLP_Results/`.

## Data Policy

The package is installable and inspectable without production-size fields or
run results. Examples may refer to locally generated arrays, but those arrays
should be distributed separately through an archival data record, Git LFS, or
a documented download step.

A scientific result should retain the ILLIAD version, configuration inputs,
dependency environment, and provenance for separately distributed data.
Authoritative attribution and redistribution provenance for the tracked
`coils.wega_with_VFCoils` geometry are outstanding release-preparation items.

Update the package version from `1.1.0` to `2.0.0` as part of
[#34](https://github.com/lcpp-org/illiad/issues/34) before tagging and publishing
the v2.0.0 release.
