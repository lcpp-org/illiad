Stitching configurations cover iota3, iota4, and iota5, each with full and flat
islands, for both potential and density (12 runs). All use ALPHA=1.0 and
SOL_BETA=0.5, and the existing SOLtrace_500c_RegularGrid connection lengths.

The SOL/Core ratio means the SOL drop divided by the core drop:
- Potential: DELTA_PHI_SOL / (DELTA_PHI_0W - DELTA_PHI_SOL) = 0.33.
- Density: (N_LCFS - N_WALL) / (N_AXIS - N_LCFS) = 0.33.

The total potential drop and axis density remain normalized to 1.0; density
at the wall remains 0.0001. Linear refers to the interior profile exponent;
the SOL retains the connection-length attenuation model.

The proposed linear interior profile paths were relative to
output/IOTA<iota>_1000sp_atol1e-9/data/:

| iota | Full island input | Flat island input |
| --- | --- | --- |
| 3 | LCFS40_full/nField_LCFS40_linear.npy | LCFS40_flat/nField_LCFS40_linear.npy |
| 4 | LCFS30_full/nField_LCFS30_linear.npy | LCFS30_flat/nField_LCFS30_linear.npy |
| 5 | LCFS11_full/nField_LCFS11_linear.npy | LCFS11_flat/nField_LCFS11_linear.npy |

The proposed profiles were absent when the inputs were prepared. Each assumed
the linear `1 - Psi_bar` convention on the selected SOL grid and LCFS. The
runs were never executed. The associated v1 SOL launchers have been retired.
