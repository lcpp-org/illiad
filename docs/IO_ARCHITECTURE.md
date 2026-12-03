# v2.0 analysis I/O contract (*proposed)

**Status: planned, not yet implemented.** This specification replaces the v1.x public
configuration and output-directory conventions for v2.0. It requires no legacy
reader or compatibility layer. Preserve existing numerical array layouts, units and
file formats unless a subsequent change gives a specific reason to revise them.

## Stage Directories

The invocation directory is the process's current working directory when the
command starts. The output root defaults to `<invocation-directory>/output/`.
An explicit `ANALYSIS.OUTPUT_ROOT` replaces that root. Resolve a relative
output root and all relative external input file paths against the invocation
directory, even when the input JSON lives elsewhere.

With the default root, the layout is

```text
inputs/
  poincare_IOTA3.json
  flux_LCFS32.json
  boris_trace001.json
output/
  IOTA3/
    manifest.json
    data/
    plots/
    logs/
    profiles/
      LCFS32/
        manifest.json
        data/
        plots/
        logs/
        transport/
          trace-001/
            manifest.json
            data/
            plots/
            logs/
```

Each stage writes only its own manifest, data, plots and logs. The resolver
constructs its path under the output root from `ANALYSIS.NAME`, `ANALYSIS.PROFILE`
and `ANALYSIS.RUN` as applicable. Each identifier must be a single nonempty
directory name. Accept names such as `IOTA3`, `LCFS32` and `trace-001`. Reject
`.`, `..`, absolute or drive-qualified paths, and names containing a slash or
backslash, including `../other-analysis`. Validate the supplied names before
joining them to the root.

A profile reads its containing magnetic/Poincaré
analysis. Transport reads its containing profile and can read magnetic fields
and Poincaré surfaces from that profile's magnetic ancestor. These fixed paths
determine parentage without directory searches or a dependency graph.

## Inputs and Numerical Parameters

The user keeps the original JSON under `inputs/`. Stages leave it untouched.
These three abbreviated inputs illustrate the proposed namespaces.

**Magnetic/Poincaré analysis**

```json
{
  "ANALYSIS": {"NAME": "IOTA3"},
  "MAGNETIC": {"CURRENT_TOR": 0.486, "CURRENT_HEL": 0.900, "ENABLE_ERRFIELD": true},
  "INTEGRATION": {"SOLVER": "LSODA", "RTOL": 2.49e-12, "ATOL": 1e-9},
  "SAMPLING": {"NLINES": 105, "NPLANES": 360}
}
```

**Flux profile**

```json
{
  "ANALYSIS": {"NAME": "IOTA3", "PROFILE": "LCFS32"},
  "FLUX": {"LCFS_INDEX": 32, "NPHI": 20, "NTHETA": 180, "SMOOTH_FCTR": 1e-6}
}
```

**Ion transport**

```json
{
  "ANALYSIS": {"NAME": "IOTA3", "PROFILE": "LCFS32", "RUN": "trace-001"},
  "ION": {"ION_MASS": 6.941, "ION_TEMP": 2.0, "CHARGE_NUM": 1},
  "PLASMA": {"ELECTRON_TEMP_EV": 50.0, "BACKGROUND_GAS_SPECIES": "He"},
  "INTEGRATION": {"DT": 1e-8, "TMAX": 0.001},
  "SAMPLING": {"NPHI": 120, "NTHETA": 90, "NPARTICLES_PER_EMITTER": 10},
  "TRACKING": {"NPHI": 60, "NTHETA": 45, "NPARTICLES_PER_EMITTER": 1, "STRIDE": 13}
}
```

The resolver uses a stage-specific map of qualified keys, validates types and
units, fills local defaults and computes derived settings before calling existing
numerical routines. For example, `MAGNETIC.CURRENT_TOR` is in kA and supplies
`CURRENT_TOR` for Poincaré or `TOROIDAL_CURRENT` for Boris. Flux reconstruction
uses `FLUX.NPHI` to derive its toroidal planes. Transport maps `SAMPLING.NPHI` to
`NPHI` for the number of toroidal launch angles and `TRACKING.NPHI` to
`TRACK_NPHI` for trace selection.
A shared leaf name never implies a shared setting.

## What crosses a stage boundary

| Consumer | Read from completed ancestors | Resolve locally |
| --- | --- | --- |
| Flux profile | Magnetic currents, coil configurations, error-field setting, field geometry and Poincaré surfaces. Use the detected LCFS as the default selection. | Explicit surface selection, flux quadrature, reconstruction grid, interpolation and smoothing. |
| Ion transport | Magnetic configuration and geometry from the magnetic ancestor. Use the profile's selected LCFS and the density and electric fields required by the run. | Ion properties, plasma parameters, collision choices, timestep, duration, emitter sampling and trace selection. |

Copy only the settings and results named for the consuming stage. An explicit
profile selection must index an available surface on the required planes. Record
the selection so transport uses the same surface. Reject transport inputs that
contradict it. Reject conflicting upstream magnetic settings and incompatible
field grids, checking axis order, coordinates, extent and periodicity as required
by the consuming routine. Different emitter and flux sampling counts are valid.

A stage may support an explicit upstream file path for a named input. Resolve
relative overrides against the invocation directory, verify the file is readable
and compatible with the expected field, grid and LCFS where applicable, and
record the effective path in the consumer's configuration. An override does not
bypass parent completion.

## Manifests and Completion

Each stage owns one compact `manifest.json`. The empty objects below show the
envelope only.

```json
{
  "schema_version": 2,
  "stage": "flux_profile",
  "complete": true,
  "configuration": {},
  "results": {}
}
```

`configuration` records the fully resolved, namespaced settings actually used,
including inherited values, defaults, derived settings and resolved input paths.
`results` holds compact calculated metadata for consumers, such as the detected
LCFS index for Poincaré or the selected LCFS index for a completed profile.
Numerical arrays belong in `data/`. The manifest requires no file inventory,
checksums or Git metadata.

1. Load the user configuration.
2. Resolve the required parent manifests and upstream file paths from the hierarchy
   and any explicit overrides.
3. Validate the effective configuration, required inputs and parent manifests.
   Stop if any required ancestor manifest is missing, incompatible or incomplete.
   If the target stage already has a completed manifest, stop before modifying
   any files unless the user explicitly requested a rerun of that stage.
4. Before writing stage outputs, publish a manifest with `complete: false`.
   This also invalidates a previous success when rerunning the stage.
5. Execute the analysis and check that it generated the required outputs for this
   run. A failed or interrupted run stays incomplete.
6. After success, write the final configuration and results with `complete: true`
   to a temporary file in the stage directory and atomically replace the manifest.
   Downstream stages may consume only completed ancestors.

**Open decision for the flux-profile implementation.** Define the required
products for each supported flux workflow before implementing its completion
check. In particular, specify when reconstruction alone suffices and when
interpolated scalar and electric-field arrays are required. Directory existence
or the success of one substep cannot establish completion.

Experimental SOL tracing and stitching, new background-plasma models and the
NVIDIA Warp implementation are outside the initial JOSS release. A later stage
can define its own inputs, parent requirements and results using the same contract.
