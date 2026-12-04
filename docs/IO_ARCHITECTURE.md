# v2.0 analysis I/O contract

**Implementation status.** The Python modules `illiad.stages` and `illiad.manifest`
implement stage paths, exclusive stage creation, parent manifest checks and
manifest publication. Nested JSON configuration and inheritance are planned for
PR #5. The Poincaré, flux and Boris commands still use their existing inputs and
I/O conventions. PRs #6–8 will integrate the new infrastructure and remove the
original mutable `illiad.io.IOHandler` after its callers migrate. The migration
preserves the existing numerical array layouts, units and file formats.

## Stage Directories

Construct `StagePaths(name, profile=None, run=None, *, output_root=Path("output"))`
at invocation time. A relative output root is anchored to the current working
directory at construction. Path construction performs no searches or writes.
The planned configuration resolver will pass `ANALYSIS.OUTPUT_ROOT` to this API
and resolve relative external inputs against the invocation directory.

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

Each stage writes its own manifest, data, plots and logs. The planned resolver
will supply `ANALYSIS.NAME`, `ANALYSIS.PROFILE` and `ANALYSIS.RUN` to the path
constructor as applicable. Each identifier must be a single nonempty
directory name. Accept names such as `IOTA3`, `LCFS32` and `trace-001`. Reject
`.`, `..`, absolute or drive-qualified paths, and names containing a slash or
backslash, including `../other-analysis`. Validate the supplied names before
joining them to the root. Names must also be safe directory components on
Windows. The magnetic analysis name `.illiad` is reserved for claims and archives.

A profile reads its containing magnetic/Poincaré
analysis. Transport reads its containing profile and can read magnetic fields
and Poincaré surfaces from that profile's magnetic ancestor. These fixed paths
determine parentage without directory searches or a dependency graph. Each
`StagePaths` value exposes `directory`, `data`, `plots`, `logs`, `manifest` and
an ordered tuple of `ancestors` (magnetic first). After moving a tree, construct
the same identities with the new output root. External paths stored by a caller
in configuration retain their recorded values.

## Planned Inputs and Numerical Parameters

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

## Planned Scientific Workflow Integration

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

Each stage owns one compact `manifest.json`. The stage labels are `magnetic`,
`flux_profile` and `ion_transport`. An initial flux-profile manifest with empty
metadata looks like this.

```json
{
  "schema_version": 2,
  "stage": "flux_profile",
  "complete": false,
  "configuration": {},
  "results": {}
}
```

The caller supplies `configuration` and `results` as JSON objects with string
keys, arrays, strings, finite numbers, booleans and null. The future resolver
will supply effective settings, including inherited values, defaults, derived
settings and resolved input paths. Results can include a detected or selected
LCFS index. Numerical arrays belong in `data/`.

The following Python example assumes `IOTA3` already has a completed magnetic
manifest. The workflow supplies the two example functions and verifies its own
required products.

```python
from illiad.manifest import read_manifest, start_stage
from illiad.stages import StagePaths

profile = StagePaths("IOTA3", "LCFS32")
with start_stage(profile, {"FLUX": {"LCFS_INDEX": 32}}) as attempt:
    calculate_profile(profile.data)
    results = verify_profile_products(profile.data)
    attempt.mark_complete(results)

metadata = read_manifest(profile)
```

`start_stage` checks the target and validates the schema, stage type and completion
of every required ancestor before creating any directories or claims. It repeats
those checks while holding the setup claim, then creates fresh `data/`, `plots/` and
`logs/` directories and publishes `complete: false` before yielding to the
writer. `mark_complete` records the workflow's verified results. A clean exit
then publishes them using a temporary file in the stage directory and atomic
replacement. An exception after marking completion, a failed completion write
or returning without marking completion leaves the manifest incomplete. Failure
during initial publication can leave a directory without a manifest. Readers
reject both states. Use `read_manifest(paths, require_complete=False)` to
inspect an incomplete manifest.

### Reruns and writer claims

An existing target, including an interrupted run, raises `FileExistsError` by
default. With `start_stage(..., rerun=True)`, an existing leaf directory is
renamed into a unique archive under `<output_root>/.illiad/<name>/archive-*/`
before creating the replacement. The archive preserves the stage's relative
path and every old file. `attempt.archived_directory` gives its location.
A stage with downstream analyses requires a new stage identifier or output root
so that existing descendants keep their original parent.

Writers use two empty directories as exclusive claims.

- `<output_root>/.illiad/<name>/setup` protects the magnetic analysis tree during
  ancestor revalidation, archiving, directory creation and initial publication.
  The writer releases it before computation, allowing siblings to run concurrently.
- `<stage>/.writer` protects one stage from reruns through computation and final
  publication. Both claims can be present during setup.

Contenders receive `FileExistsError` and can retry after the owner releases its
claim. These guarantees rely on exclusive directory creation and atomic
same-filesystem rename.

### Recovery after interruption

An abrupt exit can leave either or both claims behind. Pause new launches for
the affected analysis. Check the job scheduler or process lists on the hosts
sharing the output root and confirm that no active process owns each claim you
intend to remove. Once confirmed, use `rmdir` on each orphaned claim directory.
Keep the surrounding stage and administration directories, which hold products
and archives.

If initial publication failed after archiving, the previous manifest and products
are together under `<output_root>/.illiad/<name>/archive-*/<stage-relative-path>/`.
For example, a profile's relative path is `IOTA3/profiles/LCFS32/`. This location
also works when setup failed before returning an `attempt`. Identify the intended
archive by its manifest configuration, results and products. To retry the analysis,
leave the archive in place and start the stage with `rerun=True`. To restore the
previous run, first confirm it completed, keep writers stopped, move any partial
target aside, and restore the archived stage directory as a unit to its original
path. This keeps the manifest paired with the products it describes.

**Open decision for the flux-profile implementation.** Define the required
products for each supported flux workflow before implementing its completion
check. In particular, specify when reconstruction alone suffices and when
interpolated scalar and electric-field arrays are required. Directory existence
or the success of one substep cannot establish completion.

Experimental SOL tracing and stitching, new background-plasma models and the
NVIDIA Warp implementation are outside the initial JOSS release. A later stage
can define its own inputs, parent requirements and results using the same contract.
