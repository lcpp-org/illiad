# Changelog

Notable changes to ILLIAD are recorded here. The project follows Semantic
Versioning for the stable interfaces defined in `docs/PUBLIC_API.md`.

## [Unreleased]

### Changed

- Apply one full Langevin and one full Fokker–Planck update, when enabled,
  between the two magnetic half-rotations of the Boris push. The saved
  velocity also advances the position.
- Apply gyrofrequency correction in every Boris rotation, including startup.

### Removed

- Removed the viscous-drag and linear Fokker–Planck collision models.

## [1.1.0] - 2026-08-30

### Added

- The package-native `illiad.sol.SOLRegularizer`, chunk-oriented crossing
  source interface, `illiad-sol-regularize` command, and JSON input template.
- Append-only plane-sharded trace output and an experimental unified
  connection-length workflow. Direct `trace_regularize` runs pair
  both directions per field-line batch and accumulate fixed-size regular-grid
  statistics without retaining a raw crossing dataset.
- Package-native `illiad.sol.SOLDensity` and `illiad.sol.SOLPotential`
  analyses, their installed commands, shared SOL stitching helpers, and JSON
  input templates.
- `RBF_QUERY_BATCH_SIZE` for bounding local RBF interpolation query memory.

### Changed

- Aligned SOL density and potential defaults with the generic
  `DEFAULT/LCFS19/SOLTrace_RegularGrid` chain, propagated trace geometry and
  length metadata through regularization, and added stitcher preflight checks
  for grids, LCFS planes, vessel geometry, and trace provenance.
- Updated SOL tracing to append packed per-plane crossing shards while
  retaining compatibility with earlier monolithic NumPy crossing files.

### Fixed

- Used the total-flux array, rather than the normalized-flux array, to infer
  the number of profile toroidal planes during flux interpolation.
- Clipped the linear core-profile fraction to `[0, 1]` before SOL density
  evaluation.

## [1.0.0] - 2026-08-07

### Added

- The official PyTorch-backed `illiad.sol.SOLTracer` analysis and
  `illiad-sol-trace` command for open-field-line connection-length tracing.
- Reserved `illiad-sol-density` and `illiad-sol-potential` command names. These
  commands were placeholders and did not yet implement profile analyses.
- Periodically wrapped local 3-D flux interpolation and support for generating
  gradients from an existing regular scalar field.
- Rotational-transform-based island-chain identification and strided subset
  splitting.
- Tracked `input_files/*.example.json` templates with ignored local JSON
  working copies.

### Changed

- Consolidated supported imports under the `illiad` namespace and documented
  the installed commands as the canonical workflow interface.
- Standardized `--inputs PATH` as the active commands' configuration option.
- Added optional positional JSON input paths with explicit conflict checking.
- Defined the Boris collision selectors as `viscous_drag` and `langevin` for
  ion-neutral collisions and `linear_fp` and `fokker_planck` for ion-ion
  collisions.
- Standardized Boris emitter-major particle ordering, cosine-weighted launch
  directions, and initial-condition diagnostics.
- Updated release packaging to include small reference inputs and JSON
  templates while excluding research scripts and generated scientific data.

### Removed

- Deprecated CPU and prototype connection-length volume scripts superseded by
  `SOLTracer`.
- Root-level JSON configuration files and iota-specific Poincare examples;
  tracked templates now live under `input_files/`.

### Not Included

- Official SOL density and potential analysis classes. The prototype scripts
  remained outside the installed package and public compatibility contract.
