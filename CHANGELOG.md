# Changelog

Notable changes to ILLIAD are recorded here. The project follows Semantic
Versioning for the stable interfaces defined in `docs/PUBLIC_API.md`.

## [Unreleased]
## [2.0.0-beta.1] - 2026-12-22

- Reconstruct a single Cartesian electric field at each geometric-axis
  position from the radial derivatives around the poloidal ring (#108).
- Fix NumPy scalar sampling at the vessel wall and account for roundoff
  when converting Cartesian wall points to mesh coordinates (#104).
- Use trilinear interpolation in geometric `(rho, theta, phi)` for NumPy
  and Warp mesh sampling. This restores continuity across radial faces
  and linear variation in the first radial cell (#103).

- Defer experimental SOL tracing, crossing storage, regularization, stitching,
  and extensions to density and potential profiles to v2.1.0.

- **Breaking change (manifest schema 3)** — Add `ANALYSIS.MACHINE` and
  `ANALYSIS.BASIS` to each workflow. Use `ANALYSIS.BFIELD` for the magnetic
  configuration in all downstream inputs. Generate an immutable named basis using
  `FIELDSOLVER` settings. One manifest records HIDRA geometry, coil inputs,
  reference currents and array metadata. Magnetic configurations inherit
  that basis under `output/HIDRA/<BASIS>/magnetic/<BFIELD>/`. External magnetic
  paths, individual sidecars and historical manifests are no longer accepted.
  Start a fresh tree with the [current examples](README.md#analysis-workflow).

- Expose `illiad.fieldsolve`, `illiad.poincare`, `illiad.flux_profile` and
  `illiad.boris` for JSON-driven workflows. Import the numerical classes
  from `illiad.poincare_solver` and `illiad.boris_solver`.
- Replace `illiad-fieldsolver`, `illiad-poincare`, `illiad-flux-profile` and
  `illiad-boris` with subcommands of `illiad` or `python -m illiad`.
- Remove the `--inputs` option. Pass the JSON path positionally.
- Trace Poincaré surfaces in geometric toroidal angle using trilinear
  interpolation of precomputed derivatives. Require a consistently signed,
  nonvanishing toroidal field. Each direction stops at the requested turn
  count or the vessel wall. The optional `MAX_STEP_RAD` defaults to one
  magnetic mesh interval. Publish `toroidal_turns.npy`, `toroidalTurns.png`
  and the forward toroidal direction for straight-angle reconstruction.
- Align production defaults with the tracked flux-profile and ion-transport
  examples. Flux quadrature uses `INTEGRATE_EPSABS=0.005` and
  `INTEGRATE_EPSREL=0.005`; straight-angle reconstruction and plots are enabled
  with `SL_NTHETA=64`. RBF interpolation uses `RBF_NEIGHBORS=48`,
  `RBF_SMOOTHING=0.001` and `RBF_POINTS_PER_SURFACE_PER_PHI=180`.
- Default to a fixed 25 V plasma potential for singly charged backgrounds.
  The calculated prescription remains available through explicit electron
  temperature or saturation-current-ratio inputs. When collisions are enabled,
  the default electron and neutral gas densities are `3e18` and `3e17` m⁻³,
  respectively. Default-valued bath parameters may be listed in inputs with
  collisions disabled. Optional plane-crossing histograms use 191 radial,
  180 poloidal and 100 time bins by default.

## [2.0.0-alpha.1]

First Warp-based public alpha (`2.0.0a1` in Python package metadata).

### Warp migration

- Use native Warp kernels on CPU and NVIDIA CUDA for Biot–Savart field
  generation, SOL tracing, magnetic-field sampling, Boris transport and
  ion-neutral and ion-ion collisions. Remove the PyTorch runtime dependency.
- Keep adaptive Poincaré integration on CPU and use SciPy radial basis
  functions for profile interpolation.
- Publish four v2 commands for magnetic basis generation, Poincaré analysis,
  flux profiles and ion transport. SOL connection-length tracing and
  regularization are available through Python.

### Added

- Reconstruct straight-line magnetic coordinates on closed flux surfaces,
  with static wireframe plots, an interactive viewer from the source checkout,
  and straight-angle sampling for ion launches.
- Accumulate optional, time-resolved directional particle plane-crossing
  histograms during transport. Plot and animate saved histograms with
  source-checkout scripts.
- Add `illiad.visualization.animate_ions` for interactive ion trajectory
  playback, selected-frame PNGs and exact-resolution H.264 MP4 export from
  completed transport runs using fastplotlib.
- Restore the historical UIUC palette and Matplotlib colormap in
  `illiad.colors`. Add viewer controls for scalar colormaps, marker size,
  large particle selections, vessel wireframe opacity, and optional HIDRA
  compass and port labels. Add the source-checkout research script
  `misc_scripts/animate_ions.py`.
- Add `show_deposition` to retain selected tracked particles at their stored
  terminal positions, using the color for 0 eV in energy mode. The Python
  API defaults to off and the research script defaults to on, with
  `--deposition` and `--no-deposition` controls.
- Save the exact magnetic connection-length vector used by the summary figure
  as `data/connection_lengths.npy`, referenced by `CONNECTION_LENGTHS_FILE`.
- Load and query the assembled magnetic field from Python using
  `illiad.mesh.load_field` and `Mesh.evaluate`. Cartesian, cylindrical and
  geometrical toroidal points all return laboratory Cartesian vectors in tesla.
- Restore `illiad-fieldsolver` with a standalone v2 JSON schema, production and
  smoke HIDRA inputs, and per-set clockwise toroidal offsets. Generate raw
  NPY reference fields with F5 sidecars and SHA-256 provenance. Existing
  arrays and sidecars are protected from overwrite.
- Load an optional vertical magnetic basis and normalize bases with signed
  reference currents from JSON sidecars. Bare NPY bases use positive 1000 A.
- Accept independent unsigned coil gains, polarity switches, and a uniform
  laboratory-frame Cartesian error vector in tesla.

### Changed

- Reduce parallel CPU Poincaré tracing memory by sharing the assembled field
  through read-only NumPy mappings.
- Consolidate static diagnostics around figure-returning Matplotlib plotters
  and a scoped scientific style. Workflows retain the existing PNG locations.
  Interpolation debug mode logs the selected profile's saved plot path.
- Label HIDRA wall displays with their historical transforms and preserve
  the integer deposition histogram and angular count marginals.
- The magnetic workflow example reads the generated production basis paths.
  The restored fieldsolver uses the v2 invocation and validates tagged coil
  geometry. Flat v1 fieldsolver inputs are incompatible with this command.
- Enabling the HIDRA error-field correction supplies the fitted coil gains
  and error vector as defaults. With correction disabled, omitted gains are
  unity. Recreate magnetic and profile stages made with the earlier manifest
  format before running downstream stages.
- Apply one full Langevin and one full Fokker–Planck update, when enabled,
  between the two magnetic half-rotations of the Boris push. The saved
  velocity also advances the position.
- Apply gyrofrequency correction in every Boris rotation, including startup.
- Resolve test and background species from the atomic mass table with optional
  mass overrides and independent ion charge states. Transport input replaces
  `ION_MASS`, `ION_TEMP` and `PLASMA_DENSITY` with `MASS_AMU`,
  `INITIAL_TEMP_EV` and `ELECTRON_DENSITY`. The ion bath has its own
  `BACKGROUND_ION_TEMP_EV`. Multiply charged backgrounds require explicit
  plasma potential.
- `Boris.integrate` accepts `ion_density` in background ion number per m³.
  The standalone Coulomb update uses prepared species factors and the
  coefficient helper returns variance rates per component.

### Fixed

- Close the periodic LCFS spline explicitly so every unique Poincaré crossing
  enters the fit. Adapted from `post_ISLA` (`499041f`).
- Register HIDRA port overlays in each static deposition plot's historical
  coordinate system using the existing CSV-to-computational transform.
- Render launch arrows with the correct local coordinate order and matching
  shell. End static particle histories at the first stored impact sample.
- Use the outermost radial node at the NumPy magnetic mesh endpoint and
  preserve small minor radii in NumPy Cartesian-to-toroidal transforms.
- Allow exact magnetic-period Poincaré images for zero or purely vertical error
  fields while continuing to prefer the actual requested plane.
- Coulomb diffusion approaches a finite isotropic variance rate at zero
  relative speed, including for ions comoving with a flowing Maxwellian bath.

### Removed

- Retire the legacy Matplotlib trace animation and preview functions and
  the experimental `fastplotlib_tests` viewers, animation JSON template
  and argument files.
- Remove the redundant static `boris_plotWallPoints`, `boris_plotWallPoints3D`,
  `boris_plotFinalEnergies`, `boris_plotDepoAngles`, `boris_plotCombined_Hist`,
  and `boris_plotTracesPoincare` functions.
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
