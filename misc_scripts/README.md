# Research script arguments

[Trajectories](#trajectories) · [Plane crossings](#plane-crossings) ·
[Wireframes](#straight-angle-wireframes) · [Wall arrows](#wall-arrows) ·
[Other plots](#other-plots)

Run these tools from a Git checkout with ILLIAD installed. They are excluded
from release archives and have separate arguments from the
[four installed workflows](../docs/INPUTS.md). For each command below, use
`-h` or `--help` for syntax. Install the [viewer extras](../docs/INSTALLATION.md#optional-packages)
for interactive graphics and MP4 export.

## Trajectories

[animate_ions.py](animate_ions.py) takes three positional names in magnetic,
profile and transport order.

```bash
python misc_scripts/animate_ions.py EXAMPLE_BFIELD EXAMPLE_PROFILE typ-001
```

| Options | Use and defaults |
| --- | --- |
| `--machine`, `--basis`, `--output-root` | `HIDRA`, `standard`, `output`. |
| `--output`, `--frame` | Open a window by default. Export to MP4 or PNG. A PNG requires a zero-based saved frame, and only PNG accepts it. |
| `--ids`, `--max-particles` | Space-separated tracked particle IDs and a display limit of 30,000. |
| `--color`, `--cmap` | `energy` (default), `speed`, `solid` or `particle`. The default colormap is `UIUC`. |
| `--vmin`, `--vmax` | Energy limits default to 0 and 20 eV. For speed, set both in km/s or use automatic limits. |
| `--marker-size`, `--wire-alpha` | Marker diameter setting of 4 px and wireframe opacity of 0.3. |
| `--history`, `--history-length` | `none` (default), `trail` or `path`. History spans 24 saved levels by default. |
| `--stride`, `--fps`, `--resolution WIDTH HEIGHT` | Every second saved level. Playback uses 60 FPS. MP4 uses 120 FPS at 3840 × 2160. |
| `--compass`, `--label-ports`, `--deposition` | All on. Disable individually with `--no-compass`, `--no-label-ports` or `--no-deposition`. |
| `--port-file`, `--no-ports` | Default `input_files/HIDRA_ports.csv`. Supply a different path or hide ports. |

The [Python viewer](../docs/PUBLIC_API.md#trajectory-visualization) uses
different display defaults. In energy mode, deposited markers use the 0 eV
color. Read `impacts.npz` for impact energies.

## Plane crossings

[plot_plane_crossings.py](plot_plane_crossings.py) and
[animate_plane_crossings.py](animate_plane_crossings.py) each require the
path to [Plane_crossings.npz](../docs/IO_ARCHITECTURE.md#particle-plane-crossings)
as the first positional argument. Enable the [diagnostic](../docs/INPUTS.md#plane-crossings)
before running Boris.

| Shared options | Use and defaults |
| --- | --- |
| `--plane` | Saved computational φ in degrees. Defaults to the first saved plane. |
| `--histogram` | `count` (default), `per-launch`, `flux`, `net-flux` or `energy`. |
| `--direction` | `both` (default), `positive` or `negative` for increasing or decreasing φ. Net flux requires both. |
| `--scale`, `--cmap`, `--vmin`, `--vmax` | `linear` (default) or `log` with optional palette and limits. Signed net flux requires a linear scale. |
| `--lcfs`, `--surfaces`, `--magnetic-data` | Overlay the selected LCFS or space-separated surface indices. Optionally supply the magnetic data directory. |

**Static maps** combine all time bins unless you pass `--time-bin`
(zero-based). Use `--log-hist` for log scaling, `--r-range MIN MAX` and
`--z-range MIN MAX` for axis limits, `--figsize WIDTH HEIGHT` for inches
(6 × 6), `--dpi` for resolution (200), `--formats` for one or more of `png`
(default), `pdf` and `svg`, and `--output` for a destination directory.

**Animations** use `--first-bin` (0), `--last-bin` (inclusive, last available)
and `--stride` (1). `--cumulative` sums from bin zero. The wall is visible
by default (`--wall` or `--no-wall`). Set `--fps` (10) and
`--resolution WIDTH HEIGHT` (960 × 720). Supply an MP4 path with `--output`
to export using even dimensions.

## Straight-angle wireframes

Both scripts require `--magnetic BFIELD` and `--profile PROFILE`. The
`--machine`, `--basis` and `--output-root` defaults are `HIDRA`, `standard`
and `output`. Set `--n-psi` (10) and `--n-theta` (16) to change the number
of flux and straight-angle levels.

**[Single plane](plot_straight_angle_wireframe.py)** requires either
`--phi` in degrees or `--phi-index` for a zero-based reconstruction plane.
Use `--output` for a filename and `--show-rejected` to outline rejected
charts where geometry exists.

**[3-D view](plot_straight_angle_wireframe_3d.py)** supports the following
additional controls.

| Options | Use and defaults |
| --- | --- |
| `--nested-n-psi`, `--nested-n-theta` | Aliases for the two nested-region counts above. |
| `--island-n-psi`, `--island-n-theta` | Island counts default to half the nested counts rounded up. |
| `--psi-levels` | Space-separated levels in [0, 1] replacing both flux counts. |
| `--phi-range START END` | Inclusive clockwise degrees, wrapping at 360°. |
| `--phi-stride`, `--toroidal-stride` | Cross-section spacing (3) and longitudinal sampling (1) in saved planes. |
| `--lcfs-only`, `--fit-view` | Show just the geometric LCFS rings or frame initially visible layers. |
| `--color-by` | `family` (default), `psi`, `theta` or `region`. |
| `--size WIDTH HEIGHT`, `--png [PATH]` | 1280 × 900. Without a filename, PNG export uses the profile plots directory. |
| `--interactive`, `--no-interactive` | Window opens by default unless PNG export is requested. Select one or both outputs. |

Use `--nested`, `--islands`, `--lcfs` and `--vessel` to show those layers.
All start visible. Their opposites are `--no-nested`, `--no-islands`,
`--no-lcfs` and `--no-vessel`. Each line family also accepts its own
color, opacity from 0 to 1 and positive width in pixels.

| Family switches | Appearance options |
| --- | --- |
| `--poloidal` (on), `--no-poloidal` | `--poloidal-color`, `--poloidal-opacity`, `--poloidal-thickness` |
| `--toroidal` (on), `--no-toroidal` | `--toroidal-color`, `--toroidal-opacity`, `--toroidal-thickness` |
| `--radial`, `--no-radial` (off) | `--radial-color`, `--radial-opacity`, `--radial-thickness` |
| `--field-aligned`, `--no-field-aligned` (off) | `--field-aligned-color`, `--field-aligned-opacity`, `--field-aligned-thickness` |

## Wall arrows

[magnetic_wall_quiver.py](magnetic_wall_quiver.py) runs the two built-in
cases when launched without arguments. Pass `--inputs-json PATH` to run a
single case with a **flat JSON object** overriding the IOTA3 defaults.
It reads a named basis under the checkout's `output/HIDRA/` and writes to
`output/magnetic_wall_quiver/<ANALYSIS_NAME>/`. Use a fresh name to preserve
an earlier plot and data file.

| Flat keys | Defaults and meaning |
| --- | --- |
| `ANALYSIS_NAME`, `BASIS` | `"IOTA3_wall_quiver_1mm"` and `"standard"`. |
| `CURRENT_TOR`, `CURRENT_HEL` | `0.486` and `0.900` kA. |
| `CONFIG_TOR`, `CONFIG_HEL` | `"default_toroidal"` and `"default_helical"`. The [script loader](../illiad/_magnetic_basis.py) accepts signed numeric multipliers or mesh presets. |
| `ENABLE_ERRFIELD` | `true` adds the fitted error vector. Coil multipliers are selected separately. |
| `RMAJOR`, `RMINOR` | `0.72` and `0.19` m. Must match the basis. |
| `WALL_OFFSET_M` | `0.001` m inward. Zero samples the wall. Must be less than the minor radius. |
| `NPHI`, `NTHETA` | `60` and `25` angular samples. Integers of at least 2. |
| `PHI_WALL_OFFSET_DEG` | `18.0` degrees in the wall display transform. |
| `ARROW_MODE`, `ARROW_LENGTH_INCHES` | `"both"`, `"normalized"` or `"magnitude"`. The default length scale is `0.14` in. |
| `COLORMAP`, `VMIN`, `VMAX` | `"viridis"` and two `null` limits. Explicit bounds are nonnegative tesla, with the lower smaller than the upper. |
| `DPI` | `250`, integer of at least 2. |

## Other plots

- [Interpolation comparison](plot_flux_interpolation_comparison.py) requires
  `--field-2d` and `--field-3d` paths to same-shaped scalar arrays. Set
  `--phi-index` (−1), `--theta-index` (one quarter), `--rho-index` (midpoint)
  and `--rho-max` (0.19 m). `--output` defaults to `flux_interpolation_comparison.png`.
- [Footprint replot](plot_magnetic_footprint.py) accepts an optional positional
  NPZ file and `--output` for a PNG, PDF or SVG. The default input is the
  script's `DATA_FILE`.
- [Footprint sections](plot_magnetic_footprint_cross_sections.py) uses the
  script's `DATA_FILES` and accepts `--output-dir` for results. Both footprint
  tools require previously generated footprint data.
- [Coil sections](plotCoils2D.py), [resonance](plot_Resonance.py) and
  [surface meshing](SurfaceMesher9000.py) use settings in the source.
  The mesher also requires Gmsh.
