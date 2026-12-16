# IOTA3 island contours and straight phase

**Current finding.** The experimental chord contour improves geometry. [Integration refinement](#integration-refinement-on-s140-and-s105) leaves the S140 straight phase unreliable, with measurable solver sensitivity.

**Initial geometry assessment.** The outer tips turn back in polar angle about the production center. Even a well sampled Fourier series for one radius per angle cannot represent that behavior. The independent straight-phase XY fit generally follows these crossings more closely, but it too can lose nesting. Test a single periodic XY geometry with a monotone phase map along that curve, for example using oriented arclength. Retain radial fits on demonstrated star-shaped lobes. This is a small diagnostic study, not a convergence test or evidence that the outer launches are invariant closed surfaces.

## Data and replay

The checkout was `experiment/toroidal-angle-tracing` at `5798237`, with pre-existing edits including plot formatting. The completed HIDRA magnetic stage was `I3_veryFine_500spins_209lines_30workers`, profile `TEST_PROFILE5_1reg5_idk3_64NTHETA`. The saved three-lobe band spans launch indices 87–140. Its center reference is 109. I used 105 (inner), 96 (intermediate), 87, 139 and 140 (both ends of the band), all three lobes at 9°, 90° and 180°. Each plane has 1,000 crossings per launch, split 334/333/333. The phase check also uses all 40 saved profile planes, including the launch at 306° and the 360° seam.

Run from the repository root with the existing environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/illiad-mpl
.venv-warp/bin/python -m misc_scripts.island_surface_study
.venv-warp/bin/python -m misc_scripts.island_surface_study --resolution 8192 --out /tmp/island-high
.venv-warp/bin/python -m misc_scripts.island_surface_study --help
```

The [script](island_surface_study.py) and this report are the only new source files. The default run writes [numerical results](../output/island_surface_study/results.json) and [geometry](../output/island_surface_study/1_geometry.png), [overlays](../output/island_surface_study/2_straight.png), [diagnostics](../output/island_surface_study/3_diagnostics.png) and [angular maps](../output/island_surface_study/4_angles.png) under the ignored `output/island_surface_study/`. Use `--dataset`, `--profile`, `--planes`, `--surfaces`, `--modes`, `--reg`, `--sl`, `--ntheta` and `--angular` for other selections. The replay requires a completed v2 profile with saved full geometry, a single-loop LCFS and accepted straight-angle reference charts for the selected islands.

Median of five initial calls on 105/9°/0 was 1.33 ms for radial 24, 7.95 ms for XY 8 including frequency search, and 1.33 ms for the order-8 angular diagnostic using saved phase. Single-threaded CPU wall time was **14.67 s numerical and 15.97 s with plots**. The 8,192-point numerical cross-check took 26.75 s. No magnetic field load, generation, retracing, flux integration, volumetric interpolation, electric-field calculation or transport enters this initial saved-data analysis. Separately, a broad unit-test invocation passed 25 tests and inadvertently included synthetic RBF and electric-gradient tests outside the requested scope. These used no HIDRA data. Analytic square, self-crossing polygon and both winding signs with monotone and folded maps were also checked. A launch-plane CLI replay and a rejection-only replay passed.

## Code paths and historical comparison

- [Calculator](../illiad/flux/calculator.py#L322) restores chronological order using reverse and forward counts, accounts for an omitted launch slot and tests geometric then rank winding. A low-order rational within 0.5/transits must give localized stride-q groups of more than three points. It matches lobe centers to the smallest mean-radius chain of that multiplicity by minimum total Cartesian distance. Nested surfaces use the magnetic axis. The same radial fitter and limits apply to both. One failed lobe invalidates the plane for that launch. Finite flux and sampled LCFS containment are separate production gates. Adjacent-surface nesting is not a radial fit gate.
- [Fourier solver](../illiad/flux/fourier.py#L32) averages identical rays, weights by angular cells summing to one and penalizes squared coefficients by λm⁴. Positive input radii, at least three distinct angles and a maximum gap of 90° are required. The order starts at min(ceiling, floor((Ndistinct−1)/2)) and halves while the weighted design condition number is at least 10¹². A positive-radius bound is required after the solve. Neither gap nor positivity failure prompts an order search. No residual-driven increase or decrease occurs.
- The actual local and remote-tracking references are `post_ISLA` and `origin/post_ISLA`, both `ff930d7`. See that commit's `illiad/cli/flux_calc.py`, `illiad/flux/{regions,fourier,calculator,straight_angle}.py`, especially `fit_surface_data`. The CLI defaulted to splines. Its Fourier path had region ceilings, normally 48 for islands and 24 otherwise, with the same penalty. Insufficient samples failed outright. Rank failures alone halved the order down to two. Positivity used a sampled grid. The larger island ceiling was a preset, never an error-driven increase. Historical XY fitting also used fixed order, optional regional point caps, chronological strides and spatially sorted lobe labels. Current bidirectional chronology and explicit return offsets matter here.
- [Straight phase](../illiad/flux/straight_angle.py#L52) initializes from local winding, with return-distance minima diagnostic, then refines frequency by XY least squares. The first accepted chart supplies frequency per (surface,q). [Output](../illiad/flux/straight_angle_output.py#L151) fixes the initial outboard phase per return offset. `SL_MODES` is fixed. The penalty is N × `SL_REGULARIZATION` × m⁴ per squared XY coefficient. Training uses the first 70%, with a 10¹⁰ conditioning cutoff. `SL_MAX_REL_ERROR=0.03` bounds last-30% Euclidean RMS divided by bounding-box diagonal. Further gates include resolved winding, frequency stability (0.15 rad accumulated drift), and phase gaps ≤90°. The minimum count is max(80, 6(2M+1)). At M=24 it is 294, with observed training condition ≤39.21 and phase gaps 1.53–9.14°. A separate M=32 probe correctly stopped before fitting because it needs 390.
- [Plotting](../illiad/flux/straight_angle_output.py#L190) draws the conventional saved mesh (360 points here) and the XY rings on max(2048,64M) points. `SL_NTHETA` controls saved phase samples and constant-angle lines, halved for island lines in this checkout. The plot's containment test controls line connections. The same surface, plane, chronological lobe and Cartesian center reproduced the saved radial mesh and 8-mode XY curves within 10⁻¹² mm on the 36 eligible charts. The other nine were blocked upstream. Their direct XY fits are diagnostic only.

## Geometric results

| Lobe 0 | Largest gap | Outcome at 24 modes |
|---|---:|---|
| 87 at 180° | 127.28° | Rejected before solve |
| 140 at 180° | 105.16° | Rejected before solve |
| 139 at 180° | 86.01° | Condition 2.03×10¹², reduced to 12, positivity failed |
| 140 at 90° | 75.75° | Condition 2.26×10¹³, reduced to 12, positivity failed at default λ but passed at saved λ |

The saved run used **λ=10⁻⁵**. The schema default is **10⁻⁶**. Each matrix entry below tests 45 lobes or 15 whole surface-plane combinations. Whole success requires all lobes plus sampled containment in the same-configuration LCFS. It omits the production flux integral. Median held-out error is over individual lobes with a successful full and training fit, including those whose siblings failed. Every fifth chronological hit was withheld at fixed saved center.

| Ceiling | λ | Solved lobes | Complete / contained | Median held-out RMS mm (n) |
|---:|---:|---:|---:|---:|
| 24 | 10⁻⁵ | 42 | 12 / 12 | 0.539 (41) |
| 24 | 10⁻⁶ | 41 | 11 / 11 | 0.186 (40) |
| 48 | 10⁻⁶ | 41 | 11 / 11 | 0.186 (40) |
| 24 | 10⁻⁸ | 32 | 3 / 2 | 0.057 (29) |
| 48 | 10⁻⁸ | 32 | 3 / 2 | 0.027 (29) |

On the **same 32** contained, cross-validated lobes for the first three settings the medians were 0.355, 0.103 and 0.085 mm. Raising the ceiling retained 48 on 23 lobes and 24 on 18. Outer lobe 0 at 9° reverted to 24 on all three edge launches. For 140 there, condition at 48 was 1.09×10¹⁶. Forcing that solve is unjustified. Reducing the penalty can expose ringing. At 139/180° the weak penalty gave a positive 285 mm peak against 73 mm observed and failed containment. The small weak-penalty medians conceal severe selection effects.

At 140/9°/0 the default fit passed with **4.53 mm nearest RMS**, 10.73 mm p95, 11.21 mm maximum and 4.51 mm held-out RMS. Radial RMS was 11.92 mm. The curve had 20 sampled radial extrema and crossed the neighboring 139 fit. Default radial pairs lost nesting in 3 of 7 testable lobes. A strictly positive radial graph cannot self-intersect, but that does not ensure a good shape. On 87, 139 and 140 at 9°/0, neighboring rays less than 0.1° apart differed by up to 17.43, 30.01 and 45.88 mm. Phase-sorted data can be noisy, but the independent XY curves also reverse polar direction at all four tested orders there. This supports a local failure of the star-shaped assumption. It does not prove stochasticity or locate an exact separatrix.

## XY accuracy and phase

The following are medians for the same 18 saved-eligible outer charts (87, 139 and 140). Residual compares positions at predicted return phase. Raw distance uses nearest segments. Contour RMS uses equal arclength samples in both directions against the **saved** radial fit. Return error compares successive projected phases with the expected local advance.

| XY modes | Residual mm | Raw mm | Contour mm | Return RMS ° | Fit ms |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.583 | 0.076 | 0.830 | 0.296 | 0.47 |
| 12 | 0.550 | 0.026 | 0.820 | 0.099 | 0.62 |
| 16 | 0.549 | 0.025 | 0.820 | 0.088 | 0.86 |
| 24 | 0.549 | 0.026 | 0.820 | 0.139 | 1.34 |

All four orders passed the XY routine on all 45 individual inputs. Only 36 were eligible per order. No transverse self-intersections were detected. For 139 versus 140, equal-order sampled nesting passed 0, 5, 6 and 6 of 6 eligible pairs respectively, or 0, 7, 8 and 9 of 9 including blocked planes. These are sampled checks. The main mismatch persisted. At 140/9°/0 the 8-mode versus saved RMS/p95/max were 2.79/4.35/17.21 mm, versus 1.72/2.38/11.28 mm using default geometry. Increasing output sampling from 64 to 256 left the fit identical, while the median outer polygon approximation maximum fell from 0.196 to 0.012 mm. At fixed frequency removing the 16-mode XY penalty changed raw RMS by at most 0.000022 mm. Doubling the 4,096-point distance grid changed XY–default RMS by less than 0.000035 mm and did not change nesting decisions.

With computational phi increasing in the forward direction here, predicted phase is 2π f (integer turn + plane offset)/3 minus the saved origin. Global winding ≈1/3 identifies the chain. Local f/3 ranges from 0.005932 to 0.015676 cycles per toroidal turn. Projection onto the saved XY curves gives adjacent-plane increment RMS of 0.027° on 105 and 0.793° on 140. Across 360°→9° these were 0.025° and 0.353° after restoring the offset-specific origins. Gaps were never bridged. The outer maximum interior error reached 17.20°. These are consistency checks using fitted phases and saved hits, with no independent field-based validation of continuous 3D straightness.

## Preserving geometry and choosing order

Measured local winding is −1. The prototype fits the unwrapped periodic correction to **−θg = ϑ + Δ** in phase order, composes the default radial curve at θg, and inverts the monotone lift numerically for phase diagnostics. A slope lower bound subtracts a Fourier interpolation-error bound from the sampled minimum. Nonpositive bounds are rejected. Order 24 was added after 16 still folded on 21 charts. Acceptance below requires that derivative test, saved eligibility and complete contained default geometry. It does not certify nesting or accuracy.

| Order | Folded / 45 | Composed / 45 | All lobes / 15 | Median phase RMS ° vs XY 8 on same subset | Map fit ms |
|---:|---:|---:|---:|---:|---:|
| 4 | 32 | 13 | 0 | 1.766 vs 0.075 | 0.74 |
| 8 | 28 | 15 | 0 | 0.265 vs 0.076 | 1.17 |
| 16 | 21 | 19 | 1 | 0.188 vs 0.085 | 2.22 |
| 24 | 17 | 21 | 3 | 0.069 vs 0.090 | 3.38 |

Composed contour maxima were ≤0.00112 mm from the same geometry at finite resolution. Exact composition preserves its raw contour error too. Directly fitting the inverse correction against nonuniform geometric angles gave only 8, 9, 11 and 12 positive-bound maps, respectively. Numerical inversion of the forward correction worked more often. At 9°/0 the oriented M=24 minimum slope was +0.124 on 105 and −0.266 on 140. A positive but small slope also amplifies inversion error. On the 40-plane phase scan, M=24 had positive bounds on 117/120 saved charts for 105 but only 33/111 for 140. The scan tests angular fits alone on saved charts. Different coverage prevents a general accuracy claim. The map adds cost on top of geometry and shared frequency estimation.

A trial lowest-order rule screened radial candidates at default λ for matched train/full order, held-out RMS <0.25 mm and max <1 mm, condition <10⁸, ≤8 extrema, peak <1.05× observed, reversal <1° and nesting where tested. Only 14/45 passed, seven at order 8. An independent positive-map screen with ≤1° held-out angle and inverse RMS selected 17/45. For eligible XY charts, requiring raw RMS ≤0.1 mm, no transverse crossings and same-order nesting where tested selected 8/12/16 modes on 23/11/2 charts. These exploratory thresholds rank candidates only. Mixed-order neighbors would need a fresh joint check.

**Production proposal.** Keep the general defaults 24, 10⁻⁶ and 90° for radial fits and 8, 10⁻⁸, 0.03 and 16 output samples for straight charts pending wider testing. Use 64 samples for denser display if desired. For an island-specific trial start XY at 8 and test 12, 16 then 24 only as needed. Require held-out and joint nesting checks across lobes and planes. Flag unresolved radial reversals and test a parametric contour before using those launches for integration. The polar correction alone is too fragile near the edge. No defaults, production code or saved stages were changed.

## Follow-up — Cartesian fits in geometric angle and PCHIP composition

**Neither substitution resolves the outer-lobe problem.** PCHIP is a fast option on the two well-ordered launches. The Cartesian substitution loses more whole surfaces to self-intersection than it recovers from radial positivity failures.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/illiad-mpl \
  .venv-warp/bin/python -m misc_scripts.island_surface_study --substitutions
```

[Comparison figure](../output/island_surface_study/substitutions/substitutions.png) · [Per-chart results](../output/island_surface_study/substitutions/results.json)

The follow-up repeats the same five launches, three planes, centers, lobe slots, chronological samples and saved phase gauges. It uses no frequency search or nonlinear optimization. The common radial and Fourier-map records matched the previous JSON exactly apart from timing. The run took **10.30 s numerical, 10.62 s including plotting**. The original 15.97 s run included frequency searches and different diagnostics, so compare per-fit timings below. The new run writes under `--out` in a separate `substitutions/` directory.

### Cartesian geometry

Fit local ΔR and ΔZ independently against the original geometric angle in a two-column linear solve. The main comparison holds the angular-cell weights, m⁴ penalty, gap gate and SVD order reductions fixed. A uniform-weight control uses the existing `fit_xy` directly. Cartesian screening requires sampled winding +1 around the center, no center hit or detected transverse self-intersection, and LCFS containment. Polar-angle reversals are recorded separately because a simple Cartesian loop can be non-star-shaped. As before, nesting is a separate diagnostic. No flux is integrated.

| Fit at cap 24 | Lobes passing / 45 | All lobes passing / 15 | Median fit ms |
|---|---:|---:|---:|
| Radial, λ=10⁻⁶ | 41 | 11 | 1.17 |
| Cartesian, λ=10⁻⁶ | 36 | 6 | 0.94 |
| Cartesian uniform, λ=10⁻⁶ | 30 | 3 | 0.87 |
| Radial, saved λ=10⁻⁵ | 42 | 12 | 1.19 |
| Cartesian, saved λ=10⁻⁵ | 41 | 11 | 0.92 |

At default λ the Cartesian solve passed the gap gate on 43 lobes. Seven curves self-intersected, including both problematic orders reduced to 12. Raising the cap to 48 retained the same 6/15 complete surfaces. Reducing λ to 10⁻⁸ left only 1/15 complete at either cap. On 17 matched lobes with both full surfaces accepted and every-fifth-hit validation available, median nearest-contour held-out RMS was 0.109 mm radial and 0.110 mm Cartesian. At saved λ it was 0.355 and 0.372 mm on 32 matched lobes.

For adjacent launches 139 and 140, both methods nested only **1/3** matched lobes at 9° with default λ. Neither had two complete surfaces at 90° or 180°. At saved λ the Cartesian fit improved the 9° result from 2/3 to 3/3 but lost the 90° comparison. At 140/9°/0 the default Cartesian tip still missed the data, with 4.45 mm raw RMS versus 4.53 mm radial and 0.31 mm for the earlier 8-mode straight-phase XY fit. Changing the dependent coordinates leaves conflicting positions at nearly identical input angles.

### Periodic PCHIP

Sort by saved straight phase, unwrap the observed geometric angle with its measured winding, and interpolate that oriented lift directly. Two phase-shifted knots on each side supply interior seam slopes. Check closure, derivative continuity and the minimum of each quadratic derivative, including its interior vertex. Reject reversed or flat intervals. Compositions use the same default 24-cap geometry and saved eligibility as the original experiment. A monotone composition traverses the original loop, so it inherits its nesting.

| Map | Positive derivative / 45 | Composed on radial / 45 | Complete / 15 | Median fit ms |
|---|---:|---:|---:|---:|
| Fourier 8 | 17 | 15 | 0 | 1.20 |
| Fourier 16 | 24 | 19 | 1 | 2.25 |
| Fourier 24 | 28 | 21 | 3 | 3.56 |
| PCHIP | 18 | 18 | 6 | 0.41 |

PCHIP accepted every lobe of 105 and 96. On the **15 charts also accepted by Fourier 24**, median last-30% held-out geometric-angle RMS was 0.076° for PCHIP and 0.091° for Fourier 24. The shared frequency is fixed, so this tests the angular map alone. Interpolating the training knots exactly supplies no independent evidence of accuracy. The smallest accepted slope was 0.00188, indicating potential inverse sensitivity. Combining PCHIP with Cartesian geometry reduced acceptance to 9 lobes and 3 complete surface-planes.

All 27 outer maps reversed. Across all 40 planes, PCHIP was monotone on 240/240 saved-eligible charts for 105 and 96 and **0/315** for 87, 139 and 140. There are no accepted PCHIP pairs for an outer nesting comparison. The raw phase ordering can reflect phase error as well as geometric turning. PCHIP preserves both, so the rejections alone do not establish the physical cause.

The seam errors were below 10⁻¹³ in value and slope. Repeating with `--resolution 8192 --out /tmp/ix-high` preserved all acceptance, intersection and nesting decisions. The maximum sampled PCHIP-to-radial discrepancy decreased from 0.0110 to 0.00274 mm, consistent with polygon sampling. Keep the current defaults. For the outer lobes, the next useful experiment would change the curve parameter itself. No such change is included here.

## Follow-up — angular order and oriented chord length

**Chord length recovered the outer tip and nesting on this section. The saved straight phase still failed the monotonicity test.** This check uses only lobe 0 at 9°, with S105 as the inner control, S140 as the test and S139 as its neighbor. See the [comparison figure](../output/island_surface_study/ordering/ordering.png) and [numerical results](../output/island_surface_study/ordering/results.json).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/illiad-mpl \
  .venv-warp/bin/python -m misc_scripts.island_surface_study --ordering
```

### Separating three effects

- **Geometry.** Taking 56 consecutive local returns per approximate S140 circuit gives five simple clockwise polygons. Each has 8–9 backward polar steps, totaling 1.85–1.92° per circuit. All 15 S105 circuits have zero. Thus some reversal persists without sorting different circuits together.
- **Phase assignment.** S140's assigned phase advances uniformly by 6.4068° per local return. Sorting all 334 hits modulo one turn produces 115 backward polar steps totaling 89.67°, 43 transverse segment intersections and a 476 mm perimeter. The assigned phases fail to interleave different circuits reliably at this sampling density. This test cannot distinguish frequency error from actual nonrepeatability or crossing noise.
- **Unwrapping.** Signed increments computed directly as atan2(cross, dot) agreed with unwrapped polar differences to within 10⁻¹⁴ rad including the seam. The largest step was 59.61°. A 2π branch choice does not explain the reversals. The figure marks negative clockwise increments in red. Counts here include every reversal, whereas the earlier raw summary suppressed steps below 10⁻⁵ rad.

### Fitting centers

For S105 the bounding-box center reduced the largest gap from 11.72° to 10.49° and radial RMS from 0.054 to 0.052 mm. All five centers passed. For S140 the following results use the same 24-mode radial solver and λ=10⁻⁶. The ray test counts intersections with straight segments of the first approximate circuit on 3,600 directions. It diagnoses that polygon only.

| S140 fitting center | Gap | Rays hitting multiple segments | Radial outcome |
|---|---:|---:|---|
| Saved reference | 41.04° | 18 | Passed, 4.53 mm RMS |
| Sample mean | 165.91° | 1,939 | Outside polygon, gap failed |
| Bounding-box midpoint | 166.08° | 1,937 | Outside polygon, gap failed |
| First-circuit area centroid | 43.73° | 61 | Positivity failed |
| Shift away from centroid | 54.47° | 12 | Positivity failed |

The last shift was 75% of the minimum observed radius, or (−2.25, +5.27) mm. It reduced the maximum radius spread between rays within 0.1° from 45.88 to 39.30 mm. No tested S140 center gave monotone angular data. These are trial geometric origins only. The test does not exclude every possible center.

### One spatial ordering trial

I projected each hit onto the existing eight-mode straight-phase XY curve, sorted by the nearest segment position, then accumulated distances **between the original hits**, including closure. The parameter is scaled to 2π and signed to preserve the Cartesian fitter's counterclockwise convention. The S140 polygon wound once clockwise without transverse intersections. Its 300.23 mm length compares with 295.49–295.86 mm for the coarser chronological circuits. Every consecutive return advanced in chord position. There were still 27 turns over 90°, with shorter adjoining edges up to 0.263 mm. This is a useful approximate ordering. It does not establish exact local order. A fixed-frequency 16-mode guide also yielded zero crossings and a 299.84 mm perimeter.

| S140 fit, λ=10⁻⁶ | Nearest RMS mm | Held-out RMS mm | Maximum mm | Fit ms | Contains S139 |
|---|---:|---:|---:|---:|---|
| Radial 24 | 4.528 | 4.506 | 11.206 | 1.26 | No |
| Geometric-angle XY 24 | 4.447 | 4.423 | 11.044 | 0.99 | No |
| Chord XY 24 | 0.118 | 0.150 | 0.447 | 0.98 | Yes |
| Chord XY 48 | 0.097 | 0.122 | 0.373 | 2.22 | Yes |

Ordering added 2.18 ms. The every-fifth-hit check rebuilt the guide and chords from training positions at fixed saved frequency. Both chord orders were retained, had no sampled self-intersections and enclosed their same-order neighbor with minimum sampled separations of 0.147 and 0.162 mm. The 16-mode guide gave 0.126 and 0.102 mm RMS. For context the earlier direct straight-phase XY fits gave 0.310 mm at 8 modes and 0.041 mm at 16. Chord fitting improved the geometric-angle comparison but did not beat the best phase-based contour here.

### PCHIP and interpretation

Saved phase → spatial chord had **75 reversed intervals**, down from 115 for geometric angle, and failed the derivative test in 0.29 ms. Accumulating chords in raw phase order would force monotonicity despite 43 crossings. Using projected position as the input instead gave a positive minimum slope of 0.0187 and preserved the 48-mode contour within 0.001 mm. That input already defines the order and differs from assigned phase by 1.97° RMS. A map from saved phase trained on the first 56 hits was monotone, yet predicted the other 278 positions with 1.79 mm RMS and 10.64 mm maximum error. Only the map was restricted to one circuit in this check.

The run took 0.34 s numerically and 0.61 s including plotting. Repeating with `--resolution 8192 --out /tmp/ordhigh` preserved intersection, nesting and monotonicity decisions. Keep geometry and phase validation separate. Before using chord coordinates in production, resolve the phase inconsistency across circuits. This single section cannot establish a 3D coordinate system.

## Follow-up — local rotation and phase consistency

**A constant rate correction cannot reconcile the measured S140 ordering.** The saved mean rate is close to an independent estimate. Repeat passages of the same section vary in timing, including within the forward trace. The geometry remains useful. Do not infer an invertible straight-angle chart from that result.

[Return timing, residuals and local rates](../output/island_surface_study/phase/return_timing.png) · [Phase versus projected contour position](../output/island_surface_study/phase/phase_relation.png) · [Numerical results](../output/island_surface_study/phase/results.json)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/illiad-mpl \
  .venv-warp/bin/python -m misc_scripts.island_surface_study --phase
```

### Which rotation is measured?

At 9° on lobe 0, global magnetic-axis winding is 0.333287 on S105 and 0.333381 on S140. This identifies the 1/3 chain. Local rotation f counts circuits around **one lobe per same-lobe return**. A return takes three toroidal turns. On this section, chronological index k = 0…333 corresponds to signed forward turns T = −499.825 + 3k from launch. The increasing straight phase in cycles is fT/3 minus the offset-specific origin divided by 2π. Local geometric motion is clockwise. The chronological circuit index counts completed wraps of the projected clockwise contour parameter relative to its seam. It advances irregularly in k. The two end circuits can be partial.

[Production reconstruction](../illiad/flux/straight_angle.py#L52) initializes from ranked local winding on consecutive hits, then refines frequency against Fourier XY residuals. The distance-minima estimate of 0.0466923 on S140 includes a short final 5.23-return interval. It is flagged as discrepant and never sets the phase. [Output](../illiad/flux/straight_angle_output.py#L151) shares the first accepted frequency across the chain and retains a separate initial outboard origin for each return offset. This experiment read those values and performed no frequency optimization.

I independently enumerated grid hits from the 306° launch for 500 turns each way. The reversed backward block followed by forward hits reproduced the chronological positions across 40 sections. Launch-plane zero is omitted and consumes a slot. Lobe slots 0, 1, 2 correspond to offsets 2, 0, 1 at 9° and 1, 2, 0 at 306°. Matched centers carried their offsets across sections, with the expected +1 permutation at 360°→9°. Both directions extrapolated back to the seed within 0.00073 mm from their four nearest saved planes. All 40,000 S105 and 37,000 S140 archived phases replayed exactly. Three S140 planes lacked accepted charts. There was no evidence of a dropped turn, gauge reset or lobe swap.

### Rotation measured independently of the fit

The independent estimate uses only chronological Cartesian crossings. A line through the sample mean normal to the first principal axis defines two directed passages. Linearly interpolate their fractional return indices. Fit a common period to passage number with an independent intercept per direction. Take its reciprocal. The half-trace estimates repeat this procedure separately. Values below are cycles per same-lobe return, with extra digits to show differences.

| Launch | Saved f | Independent f | Reverse half | Forward half | Saved f/3 |
|---|---:|---:|---:|---:|---:|
| S105 | 0.04702852 | 0.04702845 | 0.04703024 | 0.04702888 | 0.01567617 |
| S140 | 0.01779671 | 0.01779962 | 0.01778873 | 0.01771120 | 0.00593224 |

Project the original chronological hits onto the unchanged 48-mode chord contour with the 8-mode guide. Both oriented lifts advanced at every return. The largest steps were 0.076 and 0.077 cycles, well within the half-cycle unwrap limit. This resolves the sampled branch under the assumption that no complete turns were missed. The raw section clock independently supports that branch. Only about six S140 circuits are available, so short-window rates remain sensitive to sampling.

The timing plot uses 32 fixed contour positions. For each position, subtract f times its interpolated return index from the integer passage count, then remove that position's mean. This separates timing errors from the large periodic variation of chord speed. RMS residuals were **0.21° on S105 and 1.16° on S140**. The S140 fitted linear trend across the record was −0.19°. Median residuals over its five complete circuits were −0.25°, −0.67°, +1.99°, +0.93° and −1.17°. Raw section estimates show a similar excursion around launch. The data show variation across circuits with no sustained linear drift.

### Why changing f is insufficient

For a degree-one monotone phase map, two points separated by N returns must enclose the same integer number of complete cycles in either lift. In particular, all advances over 56 returns must fall on the same side of one cycle. S140 advances span **0.9593–1.0206 cycles**. On central branches of the raw point cloud, the corresponding signed displacement ranges from −12.19 to +6.11 mm, independently of contour projection. All 26 advances above one cycle span launch. The reverse half alone has zero reversed intervals, but the forward half still has 14. Its 113-return advances straddle two circuits. The join is not a sufficient explanation.

Across all distinct pairs, S140 would require f greater than 0.01785714 and less than 0.01769912 simultaneously. The S105 interval 0.04702194–0.04705882 contains both estimates. Retaining the saved origins and substituting the independent rate changes end-to-end phase by −0.008° and +0.348° respectively. The periodic PCHIP retest passed on S105 with either rate. Both S140 trials had **75 reversed intervals** and were rejected before composition. The second figure labels the independent estimate as a trial. No phase labels were reassigned.

Changing the guide from 8 to 16 modes, the contour from 48 to 24 modes or the evaluation grid from 4,096 to 8,192 points preserved both main conclusions. The bounds concern these measured positions. Small projection errors can change near-ties, but the macroscopic raw displacements and the independent passage times argue against projection or interpolation alone. These finite traces cannot distinguish physical irregularity, numerical trajectory drift or a combination of the two. They do not establish chaos.

### Small geometry extension

The three original planes, five launches and three lobes give 45 charts. The full-data guide is the existing Cartesian XY solve at fixed saved frequency. Each validation fit withholds every fifth chronological hit **before** estimating the section rate, building the guide, projecting training points, accumulating chords and solving for XY. It uses original return indices, a zero gauge and no saved frequency. This supersedes the earlier conditional holdout for estimating generalization. In a check on both focus lobes, replacing held-out XY positions and the saved frequency and origin with NaNs left the training coefficients unchanged.

| Guide / contour modes | Median raw RMS mm | Median held-out RMS mm | S140/9°/0 held-out RMS mm |
|---|---:|---:|---:|
| 8 / 24 | 0.0392 | 0.0448 | 0.1503 |
| 8 / 48 | 0.0341 | 0.0388 | 0.1216 |
| 16 / 48 | 0.0341 | 0.0388 | 0.1400 |

All 45 full fits per setting passed sampled winding, intersection and LCFS checks. Training fits also had no detected transverse intersections. S140 enclosed S139 on all nine matched lobes per setting. At 8/48 the smallest sampled gap was 0.122 mm. The maximum held-out RMS was 0.152 mm. Doubling the grid changed held-out RMS by at most 0.000040 mm and two secondary S140 reversal counts by one each. The 4,096-point run took 4.03 s numerically and 4.59 s with plots.

**Recommendation before retracing.** Keep the chord geometry experimental and report phase validity independently. Retain S140's mean rate as a summary only. Before changing the phase model, compare the same raw passage times in a future independent integration-accuracy check of this single launch, particularly across the join and late forward circuits. This investigation used saved data only.

## Integration refinement on S140 and S105

### Replay and controls

Only this extension retraces fieldlines. Run the following command in the same environment as above.

```bash
.venv-warp/bin/python -m misc_scripts.island_surface_study --integration
```

The script reads the magnetic parent manifest and uses the existing basis files, coil multipliers and laboratory error field. The [separate diagnostic directory](../output/island_surface_study/integration/) holds one NPZ per launch, method, tolerance factor and direction. Each contains Cartesian crossings in metres (plane, hit, component) and solver metadata. The script reuses matching files, checks both baselines against the magnetic parent and writes [diagnostics](../output/island_surface_study/integration/results.json), [timing and winding](../output/island_surface_study/integration/phase.png) and [matched crossing separations](../output/island_surface_study/integration/separation.png). Use a fresh `--out` for new integrations. The original stages and earlier study outputs remain untouched.

The [workflow](../illiad/workflows/poincare.py) passes resolved values to [Poincare](../illiad/poincare.py). The schema's generic LSODA defaults are 2.49e−12 relative and 1e−8 absolute. The bare class defaults to Cartesian tracing with 1e−6 and 1e−16. The original **veryFine** manifest and log establish the baseline for the reported phase failure. The current `v2_magnetic_solverTest.json` and **Finest** stage already use the 10× row. The two stages have identical magnetic, geometry and sampling configurations.

| Tightening | Solver | Relative tolerance | Absolute tolerance (m) |
|---|---|---:|---:|
| 1× | LSODA | 2.49e−11 | 1e−9 |
| 10× | LSODA | 2.49e−12 | 1e−10 |
| 100× | LSODA and DOP853 | 2.49e−13 | 1e−11 |

* The launch grid gives S140 at 62.5 mm and S105 at 84.375 mm, both at θ = 180°, φ = 306°. Forward follows increasing clockwise φ. Each direction starts at the same seed, integrates continuously to 500 turns or the vessel wall and samples 1° through 360° every turn. The initial point is excluded. The 360 output planes are independent of the adaptive solver steps.
* The [angle tracer](../illiad/_poincare_angle.py) integrates R and Z in metres with φ in radians. The assembled field, ratio arrays, states and crossings are float64. The absolute tolerance dominates at these radii. The code interpolates nodal R B_R/B_φ and R B_Z/B_φ with eight opposite-volume weights. The 191 × 180 × 72 basis expands to 360 toroidal nodes for the horizontal error field. Spacings are 1 mm, 2° and 1°. A common SHA-256 digest checks the two ratio arrays across runs. No field generation or grid changes enter this test.
* The S140 baseline ran first in two processes, taking 33.48 s wall time. All 360,000 pairs of stored polar coordinates matched exactly. This justified running the remaining six bidirectional cases concurrently. The S105 baseline and S140 10× also reproduced all corresponding saved coordinates exactly, the latter against **Finest**. All 14 directional solves reached 500 turns with 180,000 hits apiece. NumPy 2.5.5 and SciPy 1.18.1 were used.

### Comparable phase measurements

At 9° the reversed backward sequence followed by the forward sequence gives lobe 0 at −499.825 + 3k toroidal turns, k = 0…333. All runs for each launch share its original 8-mode guide and 48-mode chord contour sampled at 4,096 points. Use the existing two-direction section estimator on each run's raw crossings for f (cycles per same-lobe return). Repeat the 32-marker timing RMS and angular test at that rate, retaining the saved phase origin. This allows a different mean rate in each trace. The JSON also gives the original fixed-clock comparison. No magnetic phases were rearranged.

The winding range uses all 278 overlapping advances of exactly 56 returns. They are correlated. The integer boundary at one cycle matters on S140. S105 covers about 2.63 circuits in the same interval, so its range also reflects nonuniform chord speed. The scatter is RMS shortest distance to the fixed contour, a perpendicular distance on segment interiors. Repeating the same chord fit on each trace separately checks sensitivity to the reference. Both distances are descriptive, with no holdout claim.

| Launch and solver | f | Timing RMS (°) | Reversals | Cycles in 56 returns | Fixed RMS (mm) | Refit RMS (mm) |
|---|---:|---:|---:|---:|---:|---:|
| S140 LSODA 1× | 0.01779962 | 1.170 | 75 | 0.9593–1.0206 | 0.0968 | 0.0968 |
| S140 LSODA 10× | 0.01798210 | 2.285 | 128 | 0.9954–1.0681 | 0.0725 | 0.1012 |
| S140 LSODA 100× | 0.01793832 | 1.343 | 80 | 0.9946–1.0474 | 0.0683 | 0.1309 |
| S140 DOP853 100× | 0.01795577 | 0.985 | 92 | 1.0003–1.0498 | 0.0665 | 0.1583 |
| S105 LSODA 1× | 0.04702845 | 0.213 | 0 | 2.5442–2.7058 | 0.0109 | 0.0109 |
| S105 LSODA 100× | 0.04702772 | 0.206 | 0 | 2.5441–2.7059 | 0.0107 | 0.0119 |
| S105 DOP853 100× | 0.04702748 | 0.202 | 0 | 2.5440–2.7059 | 0.0114 | 0.0126 |

With the original saved frequency the S140 baseline recovers 1.161° and 75 reversals. That same clock gives 6.203°, 4.938° and 5.437° on the three refinements. Allowing each trace its own f removes much of that mismatch. Every S140 map still fails. The chronological chord always advances, with steps below 0.078 cycle. Reversals refer to the angular mapping between successive straight-phase knots. Repeating the unchanged fit per run gives 75, 127, 82 and 91 reversals on S140 and zero throughout S105. The reference affects the absolute scatter and even its trend. Smaller fixed-contour distances alone cannot establish convergence.

**The specific 56-return contradiction changes with integration.** Of 278 S140 windows, 26, 209, 239 and 278 exceed one circuit in table order. Only DOP853 stays entirely above one. Every S140 run still has incompatible all-pairs rotation bounds. All three S105 runs admit their measured rate.

A follow-up check at 111 returns, near two circuits of the refined trajectories, localizes one shared discrepancy. Tight LSODA spans 1.9235–2.0032 circuits and DOP853 spans 1.9448–2.0038. Both exceed two on exactly the same 24 windows starting at k = 17…40, all within the reverse trace. The signed displacement along the first principal axis for 19 pairs on the central, same-direction branches ranges from −22.86 to +0.94 mm and −16.48 to +1.14 mm, respectively. This confirms the change of sign without using a chord projection. This lag was selected after inspecting the bounds. It is a consistency check on the same data.

### Early and late behavior

Early and late refer to the first and last 150 spins **outward from launch in each direction**, pooled. Marker residuals use the full-record clock and per-marker means. The last column compares positions at identical plane, direction and spin over all 360 planes directly in XYZ. DOP853 is a comparator with its own numerical error. This distance includes motion along the contour.

| Launch and solver | Marker RMS (°), early → late | Fixed contour RMS (mm) | RMS separation from tight DOP853 (mm) |
|---|---:|---:|---:|
| S140 LSODA 1× | 1.411 → 1.504 | 0.0829 → 0.1180 | 0.3403 → 7.9889 |
| S140 LSODA 10× | 2.644 → 2.926 | 0.0600 → 0.0766 | 0.0407 → 2.9599 |
| S140 LSODA 100× | 1.697 → 1.693 | 0.0616 → 0.0770 | 0.0742 → 1.3160 |
| S140 DOP853 100× | 1.287 → 1.068 | 0.0606 → 0.0740 | — |
| S105 LSODA 1× | 0.220 → 0.221 | 0.0098 → 0.0118 | 0.0042 → 0.0077 |
| S105 LSODA 100× | 0.216 → 0.207 | 0.0100 → 0.0114 | 0.0025 → 0.0041 |
| S105 DOP853 100× | 0.215 → 0.197 | 0.0104 → 0.0125 | — |

The late S140 separation falls with LSODA refinement. Early separation does not decrease consistently. Tight solvers differ late by 1.835 mm forward and 0.311 mm backward. The reverse and forward section rates differ within both tight runs (0.0180273 vs 0.0178632 for LSODA, 0.0180300 vs 0.0179001 for DOP853). With only about six S140 circuits in total these half-trace rates are descriptive. Timing RMS shows no consistent growth from early to late.

### Solver work and interpretation

No maximum step was imposed. A diagnostic subclass records the accepted step size after each SciPy step. Times include that observation and output sampling, excluding field assembly and archive writes. Each pair of times ran concurrently. The second batch took 195.43 s wall time. The JSON top-level timings cover the latest invocation, which can reuse archives. Its per-direction records retain the original solve times.

| Launch and solver | Forward / reverse (s) | RHS evaluations (millions, both) | Mean step (°) | Largest step (°) |
|---|---:|---:|---:|---:|
| S140 LSODA 1× | 33.1 / 33.5 | 10.35 | 0.0904 | 0.720 |
| S140 LSODA 10× | 56.9 / 61.5 | 16.76 | 0.0551 | 0.694 |
| S140 LSODA 100× | 84.4 / 83.9 | 23.78 | 0.0373 | 0.634 |
| S140 DOP853 100× | 190.7 / 190.6 | 71.80 | 0.1513 | 2.052 |
| S105 LSODA 1× | 38.5 / 37.8 | 10.53 | 0.0887 | 0.679 |
| S105 LSODA 100× | 84.6 / 85.2 | 24.27 | 0.0365 | 0.596 |
| S105 DOP853 100× | 192.3 / 195.4 | 72.92 | 0.1485 | 2.559 |

DOP853 occasionally steps across more than two 1° toroidal cells. Even short steps can cross radial or poloidal cell faces. Interpolated derivatives can change at these boundaries. Output spacing imposes no bound on internal steps, and local error tolerances provide no direct guarantee of return phase accuracy. These observations identify a possible sensitivity without attributing errors to particular steps.

* **Integration error contributes.** With all field and launch inputs fixed, S140's mean rate, late positions and single-circuit winding test change appreciably. The original 56-return pattern is sensitive to numerical error.
* **Irregular timing persists in the computed trajectories.** Tightening LSODA does not systematically reduce RMS or reversal count. DOP853 has the lowest S140 RMS but still fails the angular test. The two tight runs agree on a multi-circuit discrepancy that is absent in the control's all-pairs check.
* **Attribution remains inconclusive.** The tight trajectories still separate, so the size of any residual in a converged solution of this interpolated field is unresolved. Interpolation error would remain possible even with solver agreement. This experiment cannot establish physical stochasticity.

**Next step.** Keep S140's phase flagged as unreliable. Leave the geometry and production settings unchanged. If a converged phase is required, first repeat only the S140 tight pair with a shared sub-cell step cap, for example 0.1° in φ. Compare raw passage times, the 111-return discrepancy and matched late crossings before considering changes to the magnetic interpolant or phase model.
