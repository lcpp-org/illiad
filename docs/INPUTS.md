# JSON inputs and command arguments

[Quick start](../README.md#quick-start) · [Commands](#commands) ·
[Run names](#analysis) · [Check a configuration](#check-a-configuration) ·
[Output files](IO_ARCHITECTURE.md)

Start with the template for the stage you want to run. Copy it under
`input_files/` with a new name ending in `.json`. In the tables, **†** marks
a setting omitted from that stage's example. The default column tells you
what happens when you leave a key out.

| Stage | Example | JSON sections after `ANALYSIS` |
| --- | --- | --- |
| [fieldsolver](#fieldsolver) | [Basis](../input_files/v2_fieldsolver.example.json) | [FIELDSOLVER](#fieldsolver) and [coil sets](#coil-sets) |
| [poincare](#poincare) | [Magnetic](../input_files/v2_poincare.example.json) | [MAGNETIC](#magnetic), [SAMPLING](#field-line-launches), [INTEGRATION](#field-line-integration) |
| [flux-profile](#flux-profile) | [Profile](../input_files/v2_flux_profile.example.json) | [FLUX](#flux), [straight angles](#straight-angles), [INTERPOLATION](#interpolation), [GRADIENT](#gradient) |
| [boris](#boris) | [Transport](../input_files/v2_ion_transport.example.json) | [ION](#ion), [PLASMA](#plasma), [COLLISIONS](#collisions), [INTEGRATION](#ion-integration), [SAMPLING](#ion-launches), [TRACKING](#tracking), [PLANE_CROSSINGS](#plane-crossings) |

## Commands

```text
illiad fieldsolver INPUTS
illiad poincare INPUTS [--rerun]
illiad flux-profile INPUTS [--rerun]
illiad boris INPUTS [--rerun]
```

`INPUTS` is one required positional path to a JSON file. Omit the square
brackets when using an option. The same arguments work with `python -m illiad`.

| Argument | Effect |
| --- | --- |
| `-h`, `--help` | Show top-level help or put it after a command for stage help. |
| `--version` | Print the installed version and exit. Use at the top level. |
| `--rerun` | Archive and replace an existing downstream stage if it has no children or active writer. [Rerun rules](IO_ARCHITECTURE.md#reruns-and-writer-claims) |

Exit codes are `0` for success, `2` for usage or configuration errors and
`1` for handled workflow failures. Set physics and numerical options in JSON.
The CLI has no per-key overrides.

### Python arguments

| Call | `resolve_config` stage | Return value |
| --- | --- | --- |
| `illiad.fieldsolve(input_file)` | `"fieldsolver"` | `None` |
| `illiad.poincare(resolved, *, rerun=False)` | `"magnetic"` | Results dictionary |
| `illiad.flux_profile(resolved, *, rerun=False)` | `"flux_profile"` | Results dictionary |
| `illiad.boris(resolved, *, rerun=False)` | `"ion_transport"` | Results dictionary |

All four functions accept a string or `pathlib.Path`. The last three also
accept a matching `ResolvedConfig`. Pass `rerun=True` by keyword. Use a
[main guard](PUBLIC_API.md#run-the-workflow-from-python) for parallel runs.
The [Python API](PUBLIC_API.md) covers field queries, figures and viewer
arguments. Checkout-only tools in `misc_scripts/` have
separate interfaces. See [script arguments and flat JSON overrides](../misc_scripts/README.md).

## ANALYSIS

Each file is a JSON object. Put these keys inside `"ANALYSIS"`.
Copy the identifiers for completed parents exactly. Stop at the name of
your own stage. For example, a Poincaré input ends at `BFIELD`.

| Key | Default | Meaning |
| --- | --- | --- |
| `MACHINE` | Required | `"HIDRA"` for all four workflows. |
| `BASIS` | Required | Name of the coil basis in every input. |
| `BFIELD` | Required from `poincare` | Name of the magnetic configuration and trace. |
| `PROFILE` | Required from `flux-profile` | Name of the reconstruction and any fields. |
| `RUN` | Required for `boris` | Name of this transport case. |
| `OUTPUT_ROOT` † | `"output"` | Directory containing the tree. Use the same root for parents and children. |

Use a single directory name for each identifier, without path separators,
reserved device names, trailing dots or trailing spaces. Put the input JSON
**outside** the output root. Relative paths for JSON, coil files, external
fields and the output root start at the directory where you run ILLIAD.

- Keys and string choices are case-sensitive. Write counts and indices as
  JSON integers. All numbers must be finite.
- Omit optional keys to use defaults. Only rows that explicitly allow `null`
  accept it. Duplicate keys, unknown keys and inactive options can cause errors.
- Omit sections that use only defaults. Keep derived values such as `GEOMETRY`,
  `MULTIPLIER_TOR` and `N_PARTICLES` out of the input. The manifest records them.

### Check a configuration

After running the [smoke test](../README.md#quick-start), save the following as
`input_files/check.json` to inspect defaults on the coarse basis.

```json
{
  "ANALYSIS": {"MACHINE": "HIDRA", "BASIS": "smoke", "BFIELD": "check"},
  "INTEGRATION": {"NTHREADS": 1}
}
```

```python
from illiad.config import resolve_config

case = resolve_config("input_files/check.json", stage="magnetic")
print(case.paths.directory)
print(case.configuration["INTEGRATION"])
```

`resolve_config(input_file, stage, invocation_dir=None)` checks JSON and
required ancestor metadata without starting a solver or writing outputs.
Pass `invocation_dir` to change the base directory. The workflows perform
additional checks on arrays and geometry. For the production mesh, use
`"BASIS": "standard"` after generating it.

## fieldsolver

[Production example](../input_files/v2_fieldsolver.example.json) ·
[Smoke example](../input_files/v2_fieldsolver_smoke.example.json) ·
[Coil format and basis files](IO_ARCHITECTURE.md#magnetic-basis-generation)

Put all three keys in `FIELDSOLVER`. This stage creates an immutable basis.
Use a new `BASIS` for a different grid, reference current or coil alignment.

| Key | Default | Accepted input and meaning |
| --- | --- | --- |
| `MESH_SIZE` | Required | Three positive integers `[nr, ntheta, nphi]` for the full torus. `nr ≥ 2` and `nphi` must be divisible by 5. Use at least three radial and poloidal nodes for gradients. |
| `COIL_FILE` | Required | Path string to readable WEGA-format filaments. |
| `COIL_SETS` | Required | Nonempty array of objects with distinct labels. |

### Coil sets

Each object in `FIELDSOLVER.COIL_SETS` describes one family.

| Key | Default | Accepted input and meaning |
| --- | --- | --- |
| `LABEL` | Required | `"toroidal_field"`, `"Helix"` or `"Vertical_Field_Coil"`, matching the file. |
| `REFERENCE_CURRENT_A` | Required | Signed nonzero reference current in **A**. |
| `PHI_OFFSET_DEG` | `0.0` | Rotation in degrees, positive clockwise from above. Reduced to `[−180°, 180°)`. |

Include the toroidal and helical families for Poincaré analysis. Include
the vertical family for any nonzero vertical operating current.

## poincare

[Example](../input_files/v2_poincare.example.json) ·
[Saved planes and LCFS detection](IO_ARCHITECTURE.md#running-and-reading-a-magnetic-stage)

### MAGNETIC

Operating currents are signed and given in **kA**. Gains are dimensionless.
The polarity rows give winding signs before current scaling.

| Key | Default | Accepted input and meaning |
| --- | --- | --- |
| `CURRENT_TOR` | `0.486` | Toroidal current in kA. |
| `CURRENT_HEL` | `0.900` | Helical current in kA. |
| `CURRENT_VERT` | `0.0` | Vertical current in kA. |
| `ENABLE_ERRFIELD` | `true` | Boolean. Apply the fitted correction to omitted gains and error vector. |
| `CONFIG_TOR` † | `0.9448` if enabled, else `1.0` | Nonnegative gain, `"default_toroidal"` or `"reverse_toroidal"`. |
| `CONFIG_HEL` † | `0.902284` if enabled, else `1.0` | Nonnegative gain, `"default_helical"` or `"reverse_helical"`. |
| `CONFIG_VERT` † | `1.0` | Nonnegative vertical gain. |
| `POLARITY_TOR` | `"default"` or preset | `"default"` (+1) or `"reversed"` (−1). |
| `POLARITY_HEL` | `"default"` or preset | `"default"` (−1) or `"reversed"` (+1). |
| `POLARITY_VERT` | `"default"` | `"default"` (+1) or `"reversed"` (−1). |
| `ERROR_FIELD_XYZ_T` † | Fitted if enabled | Three numbers `[Bx, By, Bz]` in lab-frame tesla. Omit when disabled, which gives zero. |

A preset selects the fitted gain even when the error field is disabled.
**Explicit polarity wins.** The example sets all three polarities. Remove
the corresponding polarity key for a reverse preset to change the sign.
The [calibration](../illiad/_hidra_calibration.py) uses a horizontal field
of 1.5654 × 10⁻⁴ T at 271.5° clockwise from +X.

### Field-line launches

Put these keys in `SAMPLING`. The first seed is outermost. Radii include
both endpoints, with `0 ≤ END_RADIUS < START_RADIUS ≤ 0.19` m.

| Key | Default | Accepted input and meaning |
| --- | --- | --- |
| `IC_PHI_DEG` | `306.0` | Launch toroidal angle in degrees, clockwise from +X viewed from +Z. |
| `IC_THETA_DEG` | `180.0` | Launch poloidal angle in degrees, from the outboard midplane toward +Z. |
| `START_RADIUS` † | `0.150` | First minor radius in m. |
| `END_RADIUS` † | `0.020` | Last minor radius in m. |
| `NLINES` | `53` | Integer number of seeds, at least 2. |
| `NPLANES` | `360` | Positive integer number of output planes per turn, ending at 360°. |

### Field-line integration

Put these keys in `INTEGRATION`. Toroidal angle is the independent variable.
The toroidal field must retain one sign and stay away from zero.

| Key | Default | Accepted input and meaning |
| --- | --- | --- |
| `SPINS` | `600` | Positive integer turn limit per direction. Wall contact ends a trace early. |
| `DOUBLE_LINE` | `false` | Boolean. Also trace backward from the same seed. |
| `NTHREADS` | `-1` | Integer worker request. Positive sets a count, zero requests all CPUs, negative subtracts from CPU count, minimum one. |
| `SOLVER` | `"LSODA"` | `"LSODA"`, `"RK45"`, `"RK23"`, `"DOP853"`, `"Radau"` or `"BDF"`. |
| `RTOL` | `2.49e-12` | Positive relative tolerance. |
| `ATOL` | `1e-8` | Positive absolute tolerance for R and Z in m. |
| `MAX_STEP_RAD` † | One magnetic mesh interval | Positive maximum step in radians. Defaults to 2π divided by the full magnetic mesh toroidal count, independent of `NPLANES`. |

## flux-profile

[Example](../input_files/v2_flux_profile.example.json) ·
[Profile files and units](IO_ARCHITECTURE.md#profile-products)

Choose the product first. This determines which sections are valid.

| Goal | What to put in the JSON |
| --- | --- |
| Reconstruct surfaces only | Set `FLUX.PRODUCT` to `"reconstruction"`. Remove `INTERPOLATION` and `GRADIENT` entirely. |
| Fit a profile and compute its field | Use `"fields"`. The default fit uses a 3-D radial basis function (RBF). |
| Differentiate a supplied scalar | Use `"fields"` and set `GRADIENT.INPUT_FIELD_FILE`. Keep only `NPHI` in `INTERPOLATION`. Surface reconstruction still runs. |

### FLUX

| Key | Default | Accepted input and meaning |
| --- | --- | --- |
| `PRODUCT` | `"fields"` | `"fields"` or `"reconstruction"`. |
| `LCFS_INDEX` | `null` | Use the detected last closed flux surface (LCFS), or choose a zero-based integer in the magnetic result `AVAILABLE_SURFACE_INDICES`. |
| `NPHI` | `20` | Reconstruction planes. Integer 1–360 that divides magnetic `SAMPLING.NPLANES`. |
| `NTHETA` | `180` | Positive integer samples per fitted loop. |
| `MAX_SUBSETS` † | `4` | Positive integer upper bound on the number of island lobes considered per surface. |
| `FOURIER_MODES` | `24` | Positive integer maximum harmonic for the geometric radius of each contour. |
| `FOURIER_REGULARIZATION` | `1e-6` | Nonnegative penalty on high harmonics of the contour. Zero disables it. |
| `FOURIER_MAX_GAP_DEG` | `90.0` | Largest permitted gap in angular coverage, in degrees, greater than 0 and at most 360. |
| `INTEGRATE_EPSABS` | `0.005` | Positive absolute tolerance passed to toroidal flux quadrature. |
| `INTEGRATE_EPSREL` | `0.005` | Positive relative tolerance passed to the same quadrature. |
| `PLOT_ALL` † | `true` | Boolean. Draw per-plane reconstruction and field diagnostics. Summary plots and straight-angle plots have separate rules. |
| `BIG_MESH` † | `true` | Boolean. Save points for all fitted surfaces. With `false` save only LCFS points. |

### Straight angles

These keys also belong in `FLUX`. `FOURIER_MODES` controls the shape used
for flux integration. `SL_MODES` controls the separate fit of position
as a function of straight-line phase along each loop.

| Key | Default | Accepted input and meaning |
| --- | --- | --- |
| `STRAIGHT_ANGLE` | `true` | Boolean. Fit and save straight-line coordinates on reconstruction planes. |
| `PLOT_STRAIGHT_ANGLE` | `true` unless disabled above | Boolean. Explicit `true` also turns on the coordinate fit. |
| `SL_NTHETA` | `64` | Positive integer number of uniformly spaced phase samples per chart. |
| `SL_MODES` | `8` | Positive integer harmonic order for the phase-to-position map. |
| `SL_REGULARIZATION` | `1e-8` | Nonnegative high-mode penalty for that map. |
| `SL_MAX_REL_ERROR` | `0.03` | Positive limit on held-out RMS position error divided by the cross-section diameter. |

To keep coordinates without figures, set only `PLOT_STRAIGHT_ANGLE` to
`false`. To disable both in the example, **set both flags to `false` and
remove all four `SL_*` keys**. For a given lobe, the fit needs at least
`max(80, 6 × (2 × SL_MODES + 1))` ordered crossings. Check
[chart diagnostics](IO_ARCHITECTURE.md#straight-angle-files) for rejections.

### INTERPOLATION

| Key | Default | Accepted input and meaning |
| --- | --- | --- |
| `NPHI` | `360` | Integer number of full-turn scalar and gradient planes, at least 3. Match the full magnetic mesh for Boris. |
| `MODE` | `"3d"` | `"2d"` fits separate poloidal sections. `"3d"` uses a periodic window of neighboring magnetic planes. |
| `ALPHA` | `1.0` | Positive exponent in ψ = 1 − Ψnorm^α. A fractional exponent requires nonnegative gridded flux. |
| `GUESS_PHI_INDEX` | `-1` | Integer rank after sorting the reconstruction planes by summed inward flux. `-1` selects the largest sum. Range is `-FLUX.NPHI` to `FLUX.NPHI - 1`. |
| `INV_SURF_INDICES` † | `[]` | Array of available zero-based integer surface indices to exclude from fitting. Cannot include the selected LCFS. |
| `RBF_KERNEL` | `"multiquadric"` | Kernel name from the list below. |
| `RBF_NEIGHBORS` | `48` | Positive integer nearest-sample count per query. `null` uses all samples in the fit. |
| `RBF_SMOOTHING` | `0.001` | Nonnegative RBF smoothing parameter. |
| `RBF_EPSILON` | `100.0` | Positive RBF shape parameter. |
| `RBF_QUERY_BATCH_SIZE` † | `512` | Positive integer maximum query points per evaluation batch. |
| `DEBUG` | `false` | Boolean. Log the selected-profile diagnostic path. |

Kernel choices are `"linear"`, `"thin_plate_spline"`, `"cubic"`, `"quintic"`,
`"multiquadric"`, `"inverse_multiquadric"`, `"inverse_quadratic"` and `"gaussian"`.

**3-D fit only.** Keep the following keys in `INTERPOLATION` for `"3d"`.
Remove them when switching to `"2d"`.

| Key | Default | Accepted input and meaning |
| --- | --- | --- |
| `RBF_PHI_HALF_WINDOW` † | `2` | Positive integer planes on each side of the nearest plane. The full window `2h + 1` must fit within magnetic `NPLANES`. |
| `RBF_PHI_SCALE` | `0.72` | Positive distance scale in m/rad for toroidal separation. |
| `RBF_POINTS_PER_SURFACE_PER_PHI` | `180` | Positive integer cap on samples per surface per source plane. |

Even with gradient filtering off, a fitted profile needs a matching magnetic
plane for the LCFS mask at each target angle.
An exact field-period image also works if the horizontal error field is zero.
See [matching the grids](#matching-the-grids) before changing resolution.

### GRADIENT

| Key | Default | Accepted input and meaning |
| --- | --- | --- |
| `FILTER_OUTSIDE_LCFS` | `true` | Boolean. Zero the field beyond the LCFS plus a radial buffer. |
| `FILTER_BUFFER_M` | `0.005` | Nonnegative buffer in m. Omit if filtering is off. |
| `INPUT_FIELD_FILE` † | Use fitted profile | Path to one finite real scalar NPY array ordered `(phi, theta, radius)`. Bypasses RBF fitting and shaping. |
| `INPUT_FIELD_UNITS` † | `"normalized"` with a file | `"normalized"` gives a field in m⁻¹. `"volts"` gives V/m. Omit without a file. |

A supplied scalar produces no density file. For ion-ion collisions provide
`PLASMA.FIELD_FILE_DENSITY`. If you supplied volts, also provide a separate
normalized `PLASMA.FIELD_FILE_ELECTRIC` for Boris.

## boris

[Example](../input_files/v2_ion_transport.example.json) ·
[Fields and scaling](IO_ARCHITECTURE.md#field-compatibility-and-scaling) ·
[Transport results](IO_ARCHITECTURE.md#products-and-timing)

### ION

The test ion and background each accept the species strings `"H"`, `"D"`,
`"T"`, `"He"`, `"He-3"`, `"He-4"`, `"Li"`, `"Li-6"`, `"Li-7"` and `"Ar"`.
A mass override still requires a supported species identifier.

| Key | Default | Accepted input and meaning |
| --- | --- | --- |
| `SPECIES` | `"Li"` | Test species from the list above. |
| `CHARGE_NUM` | `1` | Positive integer test-ion charge number. |
| `INITIAL_TEMP_EV` | `2.0` | Positive launch temperature in eV for Maxwellian speeds. |
| `MASS_AMU` † | [Species mass](../illiad/utilities/physical_constants.py) | Positive test-ion mass override in amu. |

### PLASMA

| Key | Default | Accepted input and meaning |
| --- | --- | --- |
| `BACKGROUND_GAS_SPECIES` | `"He"` | [Species](#ion) shared by background ions and neutrals. |
| `BACKGROUND_MASS_AMU` † | Species mass | Positive mass override in amu for both baths. |
| `BACKGROUND_ION_CHARGE_NUM` | `1` | Positive integer background charge number. Above one, supply the potential explicitly. |
| `PLASMA_POTENTIAL` | `25.0` V for charge one | Signed voltage applied once to the normalized electric field. See the calculation option below. |
| `ELECTRON_TEMP_EV` † | `50.0` in calculation | Positive electron temperature in eV. |
| `ION_ELECTRON_SAT_CURRENT_RATIO` † | `0.5` in calculation | Positive dimensionless current ratio. |
| `BACKGROUND_ION_TEMP_EV` † | `2.0` | Positive ion bath temperature in eV for Fokker–Planck. |
| `ELECTRON_DENSITY` | `3e18` | Nonnegative electron density scale in m⁻³ for Fokker–Planck. |
| `NEUTRAL_GAS_TEMP_EV` | `0.025` | Nonnegative neutral temperature in eV for Langevin. |
| `NEUTRAL_GAS_DENSITY` | `3e17` | Nonnegative neutral density in m⁻³ for Langevin. |
| `FIELD_FILE_ELECTRIC` † | Profile electric field | Path to normalized −∇ψ in m⁻¹, ordered `(3, radius, theta, phi)`. Required if the profile lacks a usable normalized field. |
| `FIELD_FILE_DENSITY` † | Profile density when needed | Path to dimensionless density shape ordered `(phi, theta, radius)`. Allowed only with ion-ion collisions and required then if the profile lacks density. |

**Calculated potential.** With a singly charged background, remove
`PLASMA_POTENTIAL` and supply one or both calculation inputs
(`ELECTRON_TEMP_EV`, `ION_ELECTRON_SAT_CURRENT_RATIO`). Omitting all three
selects 25 V. Combining an explicit voltage with a calculation input is an error.

**External fields.** Use distinct, finite real NPY arrays on the full magnetic
grid. The solver cannot infer physical units from bare arrays. A reconstruction-only
profile requires external files for every active field.

### COLLISIONS

| Key | Default | Accepted input and meaning |
| --- | --- | --- |
| `ION_NEUTRAL` | `null` | Disabled or `"langevin"` for relaxation in the stationary neutral gas. |
| `ION_ION` | `null` | Disabled or `"fokker_planck"` for a Maxwellian background ion bath. |

Each model uses its own bath temperature and density. When that model is
off, omit those keys or leave them at their example defaults. Nondefault
values are rejected. With ion-ion collisions, the density multiplier is
`ELECTRON_DENSITY / BACKGROUND_ION_CHARGE_NUM`.

For a collisional voltage scan, this complete input reuses the standard
example's fitted profile. Save it as `input_files/Li_Vp40.json` and run
`illiad boris input_files/Li_Vp40.json` after the first three stages.
Change both `RUN` and `PLASMA_POTENTIAL` for the next case.

```json
{
  "ANALYSIS": {
    "MACHINE": "HIDRA",
    "BASIS": "standard",
    "BFIELD": "EXAMPLE_BFIELD",
    "PROFILE": "EXAMPLE_PROFILE",
    "RUN": "Li_Vp40"
  },
  "PLASMA": {"PLASMA_POTENTIAL": 40.0},
  "COLLISIONS": {"ION_NEUTRAL": "langevin", "ION_ION": "fokker_planck"}
}
```

### Ion integration

Put these keys in `INTEGRATION`. Choose a step that resolves gyromotion
and any enabled collision processes.

| Key | Default | Accepted input and meaning |
| --- | --- | --- |
| `DT` | `1e-8` | Positive Boris timestep in s. |
| `TMAX` | `0.001` | Positive time limit in s. At most `int(TMAX // DT)` updates, subject to floating-point rounding. |

### Ion launches

Put these keys in `SAMPLING`. Total particles equal the number of shell
offsets times `NPHI × NTHETA × NPARTICLES_PER_EMITTER`. The example launches
72,000 ions.

| Key | Default | Accepted input and meaning |
| --- | --- | --- |
| `LAUNCH_SURFACE_INDEX` | `null` | Use the profile LCFS, or supply a zero-based integer from magnetic `AVAILABLE_SURFACE_INDICES`. |
| `POLOIDAL_ANGLE` | `"geometric"` | Uniform spacing in local `"geometric"` or `"straight"` angle. Straight launches require accepted single-loop charts on every launch plane. |
| `NPHI` | `120` | Integer launch plane count, 1–360, dividing the magnetic plane count. |
| `NTHETA` | `60` | Positive integer emitters per shell per plane. |
| `NPARTICLES_PER_EMITTER` | `10` | Positive integer ions launched from each emitter. |
| `DELTRS` | `[0.0]` | Nonempty array of signed shell offsets in m. Zero samples the fitted contour. [Offset convention](IO_ARCHITECTURE.md#ion-transport) |

### TRACKING

These counts select a subset of ions on the **first shell** for trajectory
storage. Each of the first three counts must fit its counterpart in
`SAMPLING`. The example tracks 1,800 ions. Reducing these counts leaves the
simulated population and wall histogram unchanged.

| Key | Default | Accepted input and meaning |
| --- | --- | --- |
| `NPHI` | `60` | Positive integer launch planes to track. |
| `NTHETA` | `30` | Positive integer poloidal sites to track per selected plane. |
| `NPARTICLES_PER_EMITTER` | `1` | Positive integer tracked copies per selected site. |
| `STRIDE` | `15` | Positive integer updates between saved states. Launch and final states are retained. |

### Plane crossings

Put these keys in `PLANE_CROSSINGS`. Set `PHI_DEG` to `[90.0, 306.0]` to
tally crossings at two computational angles. The [histograms](IO_ARCHITECTURE.md#particle-plane-crossings)
use all ions, independently of `TRACKING`.

| Key | Default | Accepted input and meaning |
| --- | --- | --- |
| `PHI_DEG` | `[]` | Array of angles in degrees, unique modulo 360. Empty disables the diagnostic. |
| `NR` | `191` | Positive integer radial bins. |
| `NTHETA` | `180` | Positive integer poloidal bins. |
| `TIME_BINS` | `100` | Positive integer bins over the planned integration interval. |

The two directions share a limit of
`2 × len(PHI_DEG) × NR × NTHETA × TIME_BINS < 2³¹` histogram cells.
Counts and summed energies together take 16 bytes per cell before overhead.

## Matching the grids

These counts describe different parts of the calculation. For a new mesh,
check them before starting a long run.

| Setting | Example | Constraint |
| --- | --- | --- |
| `FIELDSOLVER.MESH_SIZE[2]` | 360 | Full magnetic grid. One stored HIDRA sector has 72 planes. |
| Poincaré `SAMPLING.NPLANES` | 360 | Available crossing planes. Can differ from the magnetic mesh. |
| `FLUX.NPHI` | 20 | Must divide 360 magnetic crossing planes in this example. |
| `INTERPOLATION.NPHI` | 360 | Match the full magnetic grid for Boris. Fitted profiles also need LCFS plane matches. |
| Boris `SAMPLING.NPHI` | 120 | Must divide the crossing count. Straight launches also require matching reconstruction planes. |
| `TRACKING.NPHI` | 60 | Cannot exceed the number of launch planes. |

For straight launches with the example's 20 reconstruction planes, one
compatible choice is `SAMPLING.NPHI=20` and `TRACKING.NPHI=10`. Confirm the
selected surface has accepted charts on all 20 planes before running.

---

[Input schema](../illiad/_config_schema.py) · [Resolver](../illiad/config.py) ·
[Command parser](../illiad/cli.py) · [Back to the README](../README.md)
