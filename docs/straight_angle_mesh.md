# Interactive straight-angle height mesh

From the repository root, using the environment with ILLIAD installed:

```bash
conda run --no-capture-output -n testenv \
  python -m misc_scripts.plot_straight_field_mesh \
  --inputs input_files/flux_calc/flux_calc_inputs.json --phi 180
```

This opens a Matplotlib 3D plot. Drag the mesh to rotate it; use Matplotlib's
navigation controls to zoom and save the current view. The radio buttons select
the height, and the slider changes the iota weight in blend mode without
resetting the camera. A desktop GUI backend is required. If your environment
defaults to Agg, add `--backend TkAgg` (or `QtAgg` with Qt installed).

The horizontal coordinates are physical `(R-R0, Z)` in metres at the selected
computational phi. The vertical coordinate is a dimensionless surface parameter,
not a third spatial coordinate. Dark curves trace the saved surfaces (constant
`hat(psi)`); colored lines join constant straight angle `theta_sl` across adjacent
accepted surfaces. Each island lobe keeps its own coordinate chart. All saved
accepted contours are shown, including isolated ones with no connecting band.

Height choices (`--height`, also selectable in the window):

| Choice | Height |
| --- | --- |
| `flux` | Existing normalized flux `hat(psi) = 1 - Psi_s/Psi_LCFS`: 0 at LCFS, 1 at axis. |
| `iota` | Saved global winding iota, not the island-local `iota_sl`. |
| `iota_normalized` | Saved endpoint-normalized and clipped `hat(iota)`. |
| `blend` (default) | `(1-w) clip(hat(psi), 0, 1) + w hat(iota)`. |

`--weight 0.5` overrides the initial weight; otherwise it uses the weight saved
in the profiles. At 0 only flux is required, and at 1 only normalized iota is
required. Intermediate weights require both components. The slider is inactive
for the three pure height choices. Missing values leave gaps, with a status
message if no finite heights remain. Normalized heights share a fixed 0–1 scale.

The normalized iota uses the references already saved by the
[surface-parameter workflow](surface_parameter_plots.md), including any explicit
axis reference and clipping. The mesh does not renormalize the subset of accepted
straight-angle surfaces. A missing axis or LCFS angle map does not change the
normalization. Nonmonotonic profiles can have several curves at one height;
these are sampled flux surfaces, not newly interpolated evenly spaced levels.

Required inputs, all from the same subanalysis:

* `data/<subanalysis>/straight_angle/Coordinates_NNN.npz`
* `data/<subanalysis>/straight_angle/diagnostics.json`, including the chosen plane
* `data/<subanalysis>/surface_parameter/profiles.npz`

The JSON argument only locates `output/<ANLYS_DIR>/data/<ANLYS_SUBDIR>`; profile
columns are matched using saved phi metadata and surface IDs. Alternatively use
`--data-dir output/<run>/data/<subanalysis>`. Choose an exact saved phi, e.g. 360
if the saved endpoint is 360 rather than 0. No nearest-plane selection occurs.
If coordinates are missing, generate them with
`misc_scripts.plot_straight_field_coordinates`. If profiles are missing, set
`PLOT_PARAMETER_PROFILES=true` in the matching flux inputs and run
`misc_scripts.plot_surface_parameters`. That requires saved normalized flux.
Keep the coordinate archive and diagnostics from the same invocation.

`--n-theta 24` sets the number of radial angle lines; `--samples 256` increases
the contour drawing resolution. Both evaluate the existing Fourier fits and
do not change their accuracy or the underlying simulation. Faces connect only
adjacent, nested contours with the same island multiplicity, lobe, and original
crossing offset, following the existing straight-angle diagnostic. Missing or
rejected surfaces remain gaps; no axis cap or separatrix interpolation is added.
The faces are a plotting interpolation, not a computed metric or volume mesh.

Use `--opacity 0` for wireframe, or `--cmap plasma` for another Matplotlib colormap.
For a static initial view, including on a headless machine:

```bash
conda run --no-capture-output -n testenv \
  python -m misc_scripts.plot_straight_field_mesh \
  --inputs input_files/flux_calc/flux_calc_inputs.json --phi 180 \
  --height blend --weight 0.5 --no-show \
  --save output/IOTA4_1000sp_atol1e-9/plots/LCFS23_fourier48_iotablend90/straight_angle/Mesh_180.png
```

`--save` writes only the requested image. The viewer does not modify any saved
coordinates, fluxes, profiles, logs, or calculation inputs.

Saved coefficients remain available for every accepted plane/surface, independent
of the interactive viewer. See [persistent exports and disk caching](straight_angle_plots.md#many-phi-planes-and-persistent-exports)
for the coverage index and uniformly sampled straight-angle STL export.
