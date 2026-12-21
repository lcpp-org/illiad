# Public Python Namespace

The preferred public import path is `illiad.*`, with shared utilities grouped
under `illiad.utilities.*`. Former `classes.*`, `utility.*`, and
`plot_funcs.*` packages have been removed.

The [public API](PUBLIC_API.md) describes the installed workflows. Numerical
research interfaces are provisional.

## Workflows and version

```python
from illiad import __version__, fieldsolve, poincare, flux_profile, boris
```

`import illiad` loads workflow dependencies only when you access a function.
See the [workflow table](PUBLIC_API.md#installed-commands) for JSON inputs,
return values and rerun options. The numerical classes now live in
`illiad.poincare_solver` and `illiad.boris_solver`.

## Stage configuration and meshes

```python
from illiad.config import ConfigError, resolve_config
from illiad.manifest import read_manifest
from illiad.stages import StagePaths
from illiad.mesh import Mesh, load_field, load_magnetic_field
```

Pass the magnetic stage's data directory to `illiad.poincare_io.load_plane`
and `load_plane_coordinates` for indexed Poincaré products.

Pass the effective configuration from `resolve_config` to `load_field` to
construct an assembled NumPy `Mesh` for `Mesh.evaluate`.
See the [field interrogation example and coordinate conventions](PUBLIC_API.md#magnetic-field-interrogation).

Pass `load_magnetic_field` a mesh initialized with the resolved major and minor
radii, the resolved `MAGNETIC` section, and `periodicity` from
`GEOMETRY.MAGNETIC_PERIODICITY`. It loads the normalized coil contributions
and sets the effective laboratory Cartesian error vector. Direct mesh calls
to `setErrorField(xyz_t)` take `[Bx, By, Bz]` in tesla. Pass an explicit
array or filename to `Mesh.loadCartesianField` and `Mesh.addFieldPerturbation`.
[Magnetic assembly contract](IO_ARCHITECTURE.md#magnetic-analysis)

## Poincare and Flux Analyses

```python
from illiad.poincare_solver import Poincare
from illiad.flux import FluxCalculator, FluxInterpolator, FluxGradientor
```

`Poincare(mesh)` precomputes the angular derivatives from the assembled
field. `run(seeds_rtp, spins, nplanes, double_line=False)` takes launch
coordinates in metres and radians and a whole number of turns per direction.

`FluxCalculator` uses measured rotational transform and low-order rational
matching for island-chain selection. `FluxGradientor` can consume a newly
interpolated profile or an existing regular scalar field.

The mesh-based flux classes take a field and numerical settings.
`FluxCalculator.process_all_phi_angles` consumes an iterable of planes.
`FluxInterpolator` takes source angles and an indexed plane reader.
`FluxGradientor.electric_field` takes a scalar array and, when filtering,
an LCFS reader. The profile workflow handles stage publication.

## Magnetic-field and SOL utilities

`illiad.fieldsolver.field_from_coils` takes a coil file, mesh size and periodicity,
major and minor radii in metres, and a mapping of coil types to currents in amperes.
It returns the Cartesian field in tesla with axes `(component, r, theta, phi)`.
It sums the file's filaments at the supplied currents. Coil parsing validates
finite vertices, consistent signed turns, and tagged closing markers.
Use `illiad fieldsolver` to generate a [named basis](IO_ARCHITECTURE.md#magnetic-basis-generation)
with per-set clockwise offsets, signed reference currents and one stage
manifest. The workflow uses `resolve_config` and `StagePaths`.

`illiad.sol.build_sol_magnetic_field` takes resolved `MAGNETIC` and `GEOMETRY`
sections and a device. `load_lcfs_boundary(magnetic_data, phi_deg, lcfs_index)`
fits the selected surface on an indexed magnetic plane. The tracer and regularizer
share plane shards in the `illiad-plane-crossings-v1` format through
`PlaneShardWriter` and `ShardedPlaneCrossingSource`. The density and potential
routines take arrays and use the LCFS geometry helpers in `illiad.sol.stitching`.

## Particles, Boris, and Collisions

```python
from illiad.particle import Ion
from illiad.boris_solver import Boris
from illiad.collisions import coulomb_factors
from illiad.utilities.physical_constants import (
    ELEMENTARY_CHARGE, JOULES_PER_EV, KG_PER_AMU, VACUUM_PERMITTIVITY,
    SPECIES_MASS_AMU, get_species_mass_amu,
)
```

`Boris(logger=...)` accepts the stage logger. `setConditions` configures the
time step and collision parameters. `integrate` takes prepared ions, fields,
tracked particle IDs and a stride, and returns wall impacts and strided histories.

Select `langevin` for ion-neutral collisions and `fokker_planck` for ion-ion
collisions. Use `None` to disable either independently. Each enabled operator
advances velocity once per full timestep between two frequency-corrected
magnetic half-rotations.

Prepare the run-constant Coulomb factors with `coulomb_factors` using masses
in kg, charge states in elementary charges, and bath temperature in eV.
`Collisions.fokker_planck` takes those factors and accepts optional Cartesian
bath flow in m/s. For direct calls, `n_b` is the background ion number density
in m⁻³. The coefficient helper returns the drag frequency, the parallel
variance rate, and the transverse variance rate per perpendicular component.
The [transport contract](IO_ARCHITECTURE.md#collision-coefficients) gives the
regularized equations and bath assumptions.

## Particle Initialization

```python
from illiad.utilities.point_generators import (
    generateSeedShells,
    generate_MB_velocities,
    ionInitializer,
)
```

`ionInitializer` takes the selected planes, surface arrays, Fourier settings,
and launch plot directory. It returns ions, combined initial velocity/position data, and
launch normals in one emitter-major order. `generate_MB_velocities` uses
Maxwellian speeds and cosine-weighted hemispherical directions.

## Coordinate Transforms

```python
from illiad.utilities.coordtrans import (
    RTP_to_XYZ,
    XYZ_to_RTP,
    RTP_to_XYZ_many,
    XYZ_to_RTP_many,
    rot_vecXYZ_byPHI,
    RTP_XYZ_JAC,
    axisShift,
    align_z_to_vector,
)
```

## Plotting

```python
from illiad import plotting
```

Magnetic and flux figure functions include `poincare_figure`,
`toroidal_turns_figure`, `connection_length_figure`, `flux_by_surface_figure`,
`selected_flux_profile_figure` and `profile_field_figure`. Transport retains
`boris_plotInitEnergies`, `boris_plotInitVelocities`, `boris_plotWallHist`,
`boris_plotCombined`, `boris_plotParticlesOverTime` and `boris_plotTraces`.
The launch workflow uses `launch_plane_figure` with prepared emitter geometry.
See the [static figure API](PUBLIC_API.md#static-figures) for figure ownership
and export.

`illiad.colors` exports `UIUC` and `UIUC_CMAP` for custom Matplotlib figures
and trajectory visualizations.

The retired static callables are `boris_plotWallPoints`,
`boris_plotWallPoints3D`, `boris_plotFinalEnergies`, `boris_plotDepoAngles`,
`boris_plotCombined_Hist` and `boris_plotTracesPoincare`.
`boris_plotCombined` provides the per-impact scatter and count marginal.

## Trajectory visualization

```python
from illiad.visualization import animate_ions
```

This entry point accepts a completed ion transport stage for interactive
playback or selected-frame PNG and MP4 output. See the
[trajectory visualization API](PUBLIC_API.md#trajectory-visualization) for
optional dependencies and usage.

Python imports from `misc_scripts` remain outside the public namespace.
