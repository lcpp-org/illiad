# Release Contents

This file describes the intended public source distribution and installed
Python package. Release artifacts are narrower than the research working tree.

## Installed Distribution

The wheel contains:

- The `illiad` package, including `illiad.cli`, `illiad.flux`, `illiad.mesh`,
  `illiad.sol`, `illiad.workflows`, and the Poincare, Boris, collision, IO, particle,
  utility and plotting modules.
- `fastplotlib_tests` standalone viewer modules.
- Distribution metadata, dependencies, the GPL-3.0-only license and three
  console commands: `illiad-poincare`, `illiad-flux-profile` and `illiad-boris`.

`illiad-boris` runs the PyTorch selected-LCFS emitter workflow from
`illiad.workflows.transport` using completed v2 stages. Production field
arrays and run directories are supplied separately.

The source distribution provides the example JSON files, documentation sources,
and reference inputs.

## Source Distribution

The source archive includes:

- `README.md`, `CHANGELOG.md`, `LICENSE`, `pyproject.toml`, `MANIFEST.in`, and
  Markdown files under `docs/`.
- The three `v2_*.example.json` stage inputs, the alternate nested magnetic
  input `poincare_inputs.example.json`, and the standalone viewer template
  `animation_inputs.example.json`.
- Python sources under `illiad/` and `fastplotlib_tests/`.
- Small reference CSV files and `input_files/coils.wega_with_VFCoils`.

SOL tracing, regularization, and profile construction are implemented by
`SOLTracer`, `SOLRegularizer`, `SOLDensity`, and `SOLPotential` under
`illiad.sol`.

## Excluded Content

- The complete `misc_scripts/` research-script directory.
- Local working JSON files under `input_files/`; only `*.example.json`
  templates are included.
- Generated analysis products under `output/`.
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
