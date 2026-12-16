# ILLIAD: A GPU-accelerated framework for magnetic topology analysis and kinetic impurity transport in stellarator plasmas

Steven Gula¹, Davide Curreli¹ **[Additional software authors, if applicable]**

¹ Department of Nuclear, Plasma, and Radiological Engineering, University of Illinois Urbana-Champaign, Urbana, Illinois, USA

**Keywords:** plasma physics, nuclear fusion, stellarators, impurity transport, magnetic topology, plasma-material interactions, GPU computing, Python

## Summary

Magnetically confined fusion plasmas interact with surrounding material surfaces through the transport of particles and energy. Understanding these interactions is particularly challenging in stellarators, where three-dimensional magnetic fields produce complex particle trajectories and spatially nonuniform interactions with plasma-facing components.

ILLIAD (ILlinois Lagrangian Ion Advection and Deposition) is an open-source Python framework for reconstructing magnetic and electrostatic fields, characterizing magnetic topology, and simulating kinetic impurity-ion transport in stellarator plasmas. The software connects magnetic coil geometry and prescribed background plasma conditions to particle trajectories and wall-arrival distributions through a modular computational workflow.

ILLIAD combines adaptive magnetic field-line integration, magnetic flux-surface reconstruction, and Monte Carlo full-orbit particle tracking with CPU and GPU computational capabilities provided by NVIDIA Warp. The framework was originally developed to investigate lithium transport and deposition during controlled evaporation experiments in the Hybrid Illinois Device for Research and Applications (HIDRA) stellarator.

## Statement of need

The three-dimensional magnetic geometry of stellarators introduces substantial complexity into the modeling of plasma transport and plasma-material interactions. Magnetic islands, stochastic magnetic regions, and open field lines influence the spatial distribution of particles arriving at material surfaces. The relationship between magnetic topology and wall interactions is further complicated by electrostatic fields, finite ion gyroradii, and collisional processes.

Investigating these relationships requires computational tools capable of representing the magnetic geometry while independently varying the physical mechanisms governing particle transport. For experimental devices where detailed three-dimensional background plasma solutions are unavailable, prescribed plasma profiles provide a practical means of investigating the sensitivity of particle transport to uncertain plasma conditions.

ILLIAD was developed to address this modeling need through an integrated workflow connecting magnetic field construction, magnetic topology analysis, background plasma representation, and kinetic impurity transport. The software is intended for researchers investigating stellarator edge physics, impurity migration, divertor configurations, and plasma-material interactions.

The modular formulation enables individual physical mechanisms to be introduced independently, facilitating comparisons between collisionless transport, electrostatic effects, and collisional transport without requiring a self-consistent plasma equilibrium or transport solution.

## State of the field

Established computational frameworks address complementary aspects of magnetic confinement and plasma-material interactions. SIMSOPT provides capabilities for stellarator magnetic configuration analysis and optimization (Landreman et al., 2021), while EMC3-EIRENE models three-dimensional edge plasma transport through coupled plasma-fluid and kinetic-neutral descriptions (Feng et al., 1997).

Monte Carlo particle-following frameworks, including ASCOT5 (Varje et al., 2019) and LOCUST ( **[citation]** ), provide comprehensive treatments of particle orbit dynamics in magnetic confinement devices. GITR provides accelerated kinetic modeling of impurity migration, material erosion, and redistribution ( **[citation]** ).

ILLIAD shares physical and numerical methods with these established frameworks. Its contribution is not the introduction of a new particle integration algorithm, but the integration of magnetic topology reconstruction and full-orbit impurity transport within a configurable Python-based research workflow.

The decision to develop ILLIAD as an independent framework arose from the requirements of experiments on HIDRA, where magnetic configurations can be reconstructed directly from coil geometry and experimental magnetic field measurements, but detailed background plasma solutions are not always available. By coupling these reconstructed magnetic configurations to controllable analytical plasma profiles, ILLIAD supports investigations of the relationship between magnetic topology and impurity transport with relatively few prescribed plasma inputs.

ILLIAD is therefore complementary to comprehensive plasma transport and material migration codes rather than a replacement for them.

## Software design

ILLIAD is organized into computational stages that separately address magnetic field generation, magnetic topology characterization, background field reconstruction, and kinetic particle transport. Intermediate numerical products are stored with configuration and provenance information, allowing computationally expensive magnetic configurations to be reused across multiple plasma conditions and particle transport simulations.

**[Figure 1: Overview of the ILLIAD computational workflow.]**

### Magnetic field construction and topology

Vacuum magnetic fields are calculated from discretized magnetic coil geometries through numerical evaluation of the Biot–Savart law. The magnetic field is decomposed into independent coil-set contributions that may be superimposed according to prescribed operating currents. Additional corrections can account for coil alignment, experimentally determined field attenuation, and magnetic error fields.

Adaptive integration of magnetic field lines generates Poincaré sections and enables the characterization of confined magnetic surfaces, rotational transform, and magnetic island structures. Closed magnetic surfaces are reconstructed from field-line intersection data, permitting numerical evaluation of enclosed toroidal magnetic flux.

**[If included in the final release: Fourier representations of magnetic surfaces additionally support the reconstruction of straight-line magnetic coordinates.]**

### Background plasma representation

Normalized toroidal magnetic flux provides a coordinate for constructing prescribed background plasma profiles within the confined plasma. Local radial basis function interpolation is used to represent reconstructed scalar profiles on a regular computational grid.

Electrostatic fields are obtained from the negative gradient of a prescribed potential distribution. Alternatively, independently generated scalar or electric field distributions may be supplied to the transport workflow.

This representation deliberately separates the specification of the background plasma from kinetic impurity transport, allowing uncertainties in plasma parameters and profile shapes to be investigated through controlled numerical experiments.

**[If verified and included in the final release: Open magnetic field-line tracing additionally provides magnetic connection-length distributions for characterization of the scrape-off layer.]**

### Kinetic particle transport

Impurity ions are treated as test particles moving through prescribed magnetic and electrostatic fields. Particle trajectories are advanced using a full-orbit Boris–Buneman integration scheme, retaining finite-gyroradius effects and avoiding the requirement for a guiding-center approximation.

Optional stochastic collision operators represent ion-neutral momentum relaxation through a Langevin formulation and Coulomb collisions with a Maxwellian background ion population through a Fokker–Planck formulation. The collision operators are incorporated through operator splitting within the particle integration algorithm.

Particle and background species, charge states, temperatures, and densities are configurable. Particle trajectories are terminated upon intersection with the modeled vessel boundary or upon reaching a prescribed simulation time.

Numerical diagnostics include particle residence times, wall-arrival locations, impact energies and angles, deposition distributions, and directional particle flux proxies obtained from crossings of selected toroidal planes.

### Computational implementation and reproducibility

ILLIAD is implemented in Python using NumPy and SciPy for numerical analysis and adaptive integration. Computationally intensive operations, including magnetic field generation, particle integration, and collision calculations, are implemented using NVIDIA Warp (Macklin, 2022), enabling execution on both CPUs and CUDA-compatible GPUs.

The computational architecture combines mature adaptive integration methods on the CPU with parallel simulation kernels for operations involving large populations of independent particles. This approach preserves flexibility in magnetic topology analysis while providing acceleration for computationally intensive kinetic simulations.

Simulation parameters are specified through structured JSON configuration files. Independent workflow stages, documented Python interfaces, numerical output manifests, and visualization routines support reproducible analysis and extension of the software.

### Verification and numerical performance

The numerical implementation is verified against analytical solutions and manufactured test problems, including magnetic fields generated by circular current loops, analytical magnetic field-line trajectories, prescribed electrostatic fields, and charged-particle motion in uniform electromagnetic fields.

Stochastic collision operators are evaluated against analytical relaxation behavior and equilibrium velocity distributions.

**[Insert quantitative verification results: magnetic field accuracy, field-line integration convergence, scalar-field gradient accuracy, Boris orbit convergence, and collision equilibrium error.]**

**[Insert results of representative HIDRA convergence studies and CPU/GPU consistency tests.]**

**[Insert representative computational performance result, specifying hardware, particle population, timestep count, numerical precision, and enabled physical processes.]**

Automated tests and reproducible numerical benchmark configurations are provided with the software repository.

## Research impact statement

ILLIAD was originally developed to investigate experimentally observed lithium deposition structures following controlled lithium evaporation in the HIDRA stellarator. The framework supported an investigation of the relationship between experimentally constrained magnetic fields, prescribed plasma conditions, and spatially resolved impurity-ion wall-arrival distributions (Gula et al., 2026).

The modular workflow enables magnetic configuration scans and investigations of electrostatic and collisional transport effects while retaining a consistent representation of the magnetic geometry.

**[Figure 2: Representative HIDRA application showing magnetic topology, reconstructed electrostatic potential, and a simulated lithium wall-arrival distribution.]**

**[Insert a quantitative result demonstrating reproducibility of a previously published HIDRA calculation using the current ILLIAD release.]**

The current release extends the original research implementation through standardized computational interfaces, optional stochastic collision models, GPU-accelerated numerical kernels, and documented verification procedures.

**[Include evidence of additional research applications, external users, independent installation or reproduction, conference contributions, or integration into other experimental analyses, as available.]**

## AI usage disclosure

Generative AI tools, including OpenAI ChatGPT and Codex **[identify models and versions used]**, were used to assist software refactoring, implementation of numerical routines, development of automated tests, preparation of software documentation, and initial manuscript drafting.

**[Complete following human review: Describe the extent of AI assistance and confirm that the human authors made the scientific and architectural decisions, reviewed and edited the generated contributions, and independently verified their numerical correctness using analytical tests, numerical convergence studies, and regression comparisons.]**

## Acknowledgements

The authors acknowledge the contributions and support of the Laboratory of Computational Plasma Physics and the Center for Plasma-Material Interactions at the University of Illinois Urbana-Champaign.

**[Insert individual acknowledgements, funding agencies, grant numbers, and computational resource acknowledgements.]**

## References

**[Bibliography to be maintained in paper.bib. Include the original ILLIAD research publication, related software packages, and references supporting the principal numerical methods.]**