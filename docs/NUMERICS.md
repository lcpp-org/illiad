# Numerical methods and assumptions

[Input reference](INPUTS.md) · [Array layouts](IO_ARCHITECTURE.md) ·
[Magnetic field](#magnetic-field) · [Field lines](#field-line-tracing) ·
[Flux](#closed-surface-reconstruction) · [Transport](#ion-transport)

## Magnetic field

The Warp solver uses midpoint Biot–Savart integration on closed filaments.
Mesh coordinates are float32. Filament coordinates and field accumulation
are float64. Each coil family has its own signed reference current in amperes.
The [basis metadata](IO_ARCHITECTURE.md#basis-metadata) records the normalization.

Each basis is scaled by `polarity_sign × gain × (1000 × CURRENT / REFERENCE_CURRENT_A)`.
The sign of the operating current and the sign of the reference current both
enter this ratio. Both mesh backends add the effective
error vector once, after rotating the interpolated coil field into the lab
frame. The vector is independent of coil scaling and the stored sector.
Error vectors with zero horizontal components preserve the declared physical
symmetry. A nonzero horizontal component requires actual Poincaré planes for
plane matches. Boris continues to use the stored sector count to index
full-turn electric and density arrays.

### Interpolation and boundaries

NumPy and Warp sample scalar fields and Cartesian vector components in
FP64 using trilinear interpolation in geometric `(rho, theta, phi)`. For each
coordinate with fractional cell position `t`, the lower and upper factors
are `1 - t` and `t`. Their products give eight nonnegative in-cell weights
that sum to one. Adjacent cells agree on a shared face, including across
periodic seams after frame alignment. The rule reproduces constants and
functions linear in each coordinate separately, including mixed products.
Derivatives can jump at faces. The rule does not enforce zero magnetic
divergence, discrete energy conservation or conservative particle deposition.

At the vessel wall the last radial cell uses its upper node. Public magnetic
queries reject exterior points beyond roundoff. Unclamped internal trial
points retain the radial remainder in the final cell. Boris clamps exterior
samples to the wall and remaps the same corners to full-torus plasma fields.

## Field-line tracing

Launches follow +B for the requested number of toroidal turns or to the
first wall contact. A double line also follows −B from the same launch
with an independent turn limit. The sign of the toroidal field sets the
forward direction in computational φ, positive clockwise from above.

The tracer precomputes `dR/dφ = R B_R / B_phi` and `dZ/dφ = R B_Z / B_phi`
in FP64 on the magnetic mesh and interpolates both derivatives trilinearly
in geometric `(rho, theta, phi)`. The coil field repeats in the cylindrical
basis. For a horizontal laboratory error, the tracer projects the error
vector at each node across the full torus. The nonnegative interpolation weights
sum to one, so the largest nodal speed in the R–Z plane bounds the
interpolated speed used for wall screening.

Toroidal angle must advance monotonically. Preflight requires finite
`B_phi` of one sign bounded away from zero and logs the minimum nodal
`|B_phi|`. For a horizontal laboratory field of magnitude `H`, its exact
toroidal projection differs from its linear chord by at most
`H * dphi² / 8`. If the nodal margin is too small to rule out cancellation,
preflight checks interior minima of the linear coil component plus the
exact laboratory projection along toroidal edges. This check assumes
linear interpolation of the coil field between samples. It cannot rule
out unresolved reversals in the physical field.

The solver advances in blocks of up to eight turns and samples the prescribed
plane angles directly. The optional positive `INTEGRATION.MAX_STEP_RAD`
defaults to one magnetic mesh interval, `2π / (field periods × stored
toroidal nodes)`, independent of `NPLANES`. The resolved configuration,
manifest and log record the effective limit in radians. Larger overrides
can skip localized perturbations even with many output planes.

The launch point itself is omitted. The tracer checks near-wall steps for an exit followed by re-entry
using the solver's dense trajectory. An unresolved grazing contact fails
the trace. A wall hit coincident with an output plane within roundoff
includes that crossing once.

The [LCFS detection rule](IO_ARCHITECTURE.md#interpreting-the-lcfs) is a
finite-time confinement criterion. Check the section geometry and repeat
with longer traces and tighter tolerances when the boundary matters.

## Closed-surface reconstruction

On each plane, the Cartesian mean of the innermost launch's finite crossings
in the $(R-R_0,Z)$ plane estimates the magnetic axis. This launch must supply
a single axis reference. A detected island chain there fails the stage. Each ordinary contour
uses this origin. The local angle $\theta$ increases counterclockwise from
positive $R-R_0$. The radius in metres is

$$
r(\theta) = a_0 + \sum_{m=1}^M [a_m \cos(m\theta) + b_m \sin(m\theta)].
$$

The coefficient vector contains the mean term followed by alternating cosine
and sine amplitudes, all in metres. The fit averages exact duplicate angles
modulo $2\pi$. Each distinct angle receives half of each adjacent angular gap
as its weight, normalized over a full turn. Weighted least squares includes
the penalty $\lambda \sum_m m^4(a_m^2+b_m^2)$, where
$\lambda$ is `FOURIER_REGULARIZATION`. Zero disables the penalty.
`FOURIER_MODES` caps $M$ for each loop. The fit uses at most
$(n-1)/2$ harmonics for $n$ distinct angles and halves the order if the
weighted design is ill-conditioned. The log records reductions. At least three
distinct angles, adequate coverage including across the seam
(`FOURIER_MAX_GAP_DEG`), and a positive local radius are required.

For double-line parents, both flux products use the saved forward count to
join the reverse hits in reverse order to the forward hits. When the seed lies
exactly on a crossing plane, the detector excludes its initial point in both
directions. Between two populated legs the calculator counts that seed once
for winding and lobe stride. Only measured crossings enter centroids and fits.
The LCFS-only fit on each target plane uses the counts for its source plane.

For an island chain, the calculator estimates the winding from chronologically
ordered crossings about the magnetic axis. A match to a low-order rational
$p/q$ supplies a candidate lobe count. Striding by $q$ must give localized
groups, each spanning less than a half-turn about the magnetic axis.
For each $q$, the surface with the smallest mean lobe radius supplies
the reference lobe centroids. The calculator matches the other groups to
these centers by minimum total Cartesian distance, then fits each lobe about
its matched center. Saved centers and points retain chronological lobe order.

The quadrature evaluates the same fitted contour as the output mesh. For
local radius $s$, it integrates $B_\phi\,s\,ds\,d\theta$ from $s=0$ to
$r(\theta)$ over a full turn. It translates each quadrature point to
geometric-axis mesh coordinates before interpolating the Cartesian field.
For clockwise computational $\phi$, $B_\phi=-B_x\sin\phi-B_y\cos\phi$.
A split surface encloses the sum of its lobe fluxes. The fitted profile applies
alpha after interpolation of the normalized flux grid.

The model requires one radius per local angle. Uneven or sparse crossings can
bias the centroid or leave too little angular coverage. Near-rational winding
and missed crossings can make the lobe assignment ambiguous. The fit and
sampled LCFS containment checks cannot establish global nestedness or locate
an island O-point. Lobes must represent distinct, disjoint loops for their
flux sum to be meaningful. The radial representation excludes folds,
stochastic bands, separatrix fitting and domain stitching.

### Straight-line coordinates

The geometric Fourier contour supplies the boundary for integration.
A separate fit uses ordered crossings to estimate a phase that advances
uniformly per return. For a q-lobe chain, a local return spans q toroidal
turns. ILLIAD fits the two Cartesian cross-section coordinates versus this
phase, with a common return frequency for a given surface and multiplicity
across planes. It checks the prediction on the final 30% of the crossings.
The relative error divides the RMS position error by the diagonal of the
sampled bounding box. A rejected chart can coexist with a valid geometric
flux fit. See the [chart files](IO_ARCHITECTURE.md#straight-angle-files).

## Scalar profile and electric field

The interpolator preserves the historical profile ranking by summed inward
flux (1 − Ψnorm), the selected plane's validity mask, and an explicit magnetic
axis sample (Ψnorm = 0). In 2-D mode, off-plane targets linearly blend the
bracketing poloidal RBF fits, including across the seam. In 3-D mode a
wrapped magnetic-plane window is centered on the nearest source and the RBF
is evaluated at the actual target angle. At the geometric axis, the
interpolator retains the poloidal mean of the repaired first radial shell.
Radial nodes include zero and the vessel radius. Poloidal nodes start at
one spacing and end at 2π.

After RBF interpolation and axis regularization, each target plane uses its
innermost launch to center a Fourier fit of the selected single-lobe LCFS.
The saved grid retains interior RBF values, including overshoots. On and
outside the fitted contour it contains exactly 1, giving a shaped profile of
zero for every positive alpha. Fractional alpha still requires nonnegative
interior flux. The gradient is taken from this shaped profile, so a stencil
crossing the LCFS can produce a nonzero field immediately outside it.
The optional gradient filter zeros the field beyond the nearest magnetic
plane's LCFS crossings plus the configured radial buffer.

### Geometric axis

The [gradient operator](../illiad/flux/gradient.py) takes second-order radial
differences and centered periodic angular differences. At zero minor radius
all poloidal indices on one toroidal plane represent the same physical point.
A supplied scalar should take one value there.

At that point the usual poloidal derivative divided by radius is undefined.
The solver projects the one-sided radial field onto the first cosine and
sine harmonics to recover the cylindrical radial and vertical components.
It retains the toroidal derivative with the major-radius metric and stores
one Cartesian vector across all coincident nodes. The field there can be
nonzero because the magnetic axis can be displaced from the geometric axis.

## Ion transport

The full-orbit model advances trace ions in prescribed fields with stationary
background populations. It does not evolve the background or deposit charge
back onto the field mesh.

### Boris update

Startup applies the electromagnetic Boris push over −DT/2 to establish the
staggered velocity. Each update samples the fields and ion density, if used,
at the starting position. The velocity push applies an electric half-kick,
a magnetic half-rotation, a full DT of Langevin collisions if enabled, a full
DT of Fokker–Planck collisions if enabled, the second magnetic half-rotation,
and the second electric half-kick. Position then advances with the resulting
velocity. With both collisions disabled the two magnetic half-rotations
reduce to one full rotation. The sequence follows the mid-velocity-push method
of [Vay et al. (2025)](https://doi.org/10.1103/PhysRevE.111.025306), with
prescribed-background collision operators in place of their PIC collision step.

Gyrofrequency correction uses the tangent of half the physical gyrophase
for the signed rotation duration. For a half-rotation this is a quarter of
the full-step gyrophase. The rotation is the identity at zero magnetic field.
Choose `DT` so both the local gyrophase `|q| |B| DT / m` and each collision
rate times `DT` remain small. Correcting gyrophase for a locally frozen
field still leaves error in the position advance and in spatially varying
fields.

### Collision coefficients

Langevin uses the incoming ion speed relative to the stationary gas, background
neutral velocity variance `k_B T_g / m_g`, and a constant momentum-transfer
cross-section of 10⁻¹⁹ m². This approximate stochastic relaxation omits
species-pair and energy dependence of the cross-section and does not in general
thermalize the test ions to a Maxwellian.

The Coulomb bath is Maxwellian. The transport workflow uses a stationary bath
and a fixed Coulomb logarithm of 10, a weak-coupling approximation whose
accuracy depends on plasma conditions and species. With relative speed `r`,
bath thermal speed `v_b = sqrt(2 k_B T_b / m_b)`, and `x = (r/v_b)^2`,
let `C = n_b (Z_a Z_b e²)² lnΛ / (4π ε₀² m_a²)`. The update evaluates
`F(x) = ψ(x)/x^(3/2)` using its cubic series near zero.
It computes the drag frequency `C (1 + m_a/m_b) F/v_b³`,
parallel variance rate `C F/v_b`, and transverse variance rate per component
`C [(x - 1/2) F + (2/√π) exp(-x)]/v_b`. These are increment variance rates
in (m/s)² per second. The diffusion tensor in the forward equation is half
the covariance rate when the differential operator carries no separate
factor of one-half. At zero relative speed both rates reduce to
`4 C / (3 √π v_b)` and there is no drag increment.

See [collision inputs](INPUTS.md#collisions) for the bath parameters and
[field scaling](IO_ARCHITECTURE.md#field-compatibility-and-scaling) for the
conversion from normalized density to background ion number density.
