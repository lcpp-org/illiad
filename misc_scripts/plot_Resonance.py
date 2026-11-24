"""Plot cold electron-cyclotron harmonics and an assumed-density UHR layer.

Run ``python misc_scripts/plot_Resonance.py --help`` for command-line options.
Example: ``python misc_scripts/plot_Resonance.py output/MY_RUN --lcfs-index 27``.
You can also edit the settings below or pass overrides to ``plotResonance({...})``.
Set ANLYS_DIR to a saved Poincare run, or use LCFS_ANLYS_DIR for a separate
source run. LCFS_INDEX=None selects the log's LCFS; integers select a surface.
Density is n_e,LCFS inside the selected saved surface and decays as
exp(-d / lambda_n) outside, using the shortest poloidal distance d to its
fitted boundary. UHR satisfies sqrt(f_ce**2 + f_pe**2) = f_RF.
These resonance contours locate possible resonances, not heating deposition.
"""

import argparse
import os
import sys
from pathlib import Path

# Allow running from any subdirectory: resolve the project root relative to this file
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.path import Path as PlotPath
from scipy.constants import elementary_charge, electron_mass, epsilon_0

from illiad.io import IOHandler
from illiad.mesh import Mesh
from illiad.sol.tracer import (
    load_lcfs_boundary, load_poincare_settings, minimum_boundary_distance,
)


# Manual field settings, used only when USE_POINCARE_FIELD_SETTINGS=False.
CURRENT_TOR = 0.581 # [kA]
CURRENT_HEL = 0.581 #0.790 # [kA]
CONFIG_TOR = "ideal_toroidal" #"default_toroidal"
CONFIG_HEL = "ideal_poloidal" #"default_poloidal"
ENABLE_ERRFIELD = False

RF_FREQUENCY_HZ = 2.45e9
HARMONICS = (1, 2, 3)  # s * f_ce = f_RF; 1 is the fundamental.
# Requested WEGA comparison: Podoba et al., Phys. Rev. Lett. 98, 255003 (2007).
# https://doi.org/10.1103/PhysRevLett.98.255003
# B_ce = 2*pi*m_e*f_RF/e; this is a reference contour, not an absorption model.
PODOBA_B_CE_FRACTION = 0.65
NE_LCFS_M3 = 1.0e17  # Assumed electron density at/inside the LCFS [m^-3].
DENSITY_DECAY_LENGTH_M = 0.01  # SOL density e-folding length [m].
LCFS_INDEX = None  # None: use Poincare log's LCFS; integer: select a zero-based surface.
LCFS_ANLYS_DIR = None  # None: read Poincare data/log from ANLYS_DIR; or specify another run.
USE_POINCARE_FIELD_SETTINGS = True  # False: use CURRENT_*/CONFIG_*/ENABLE_ERRFIELD above.

ANLYS_DIR = "Resonance_test"  # Set to the saved run, or set LCFS_ANLYS_DIR above.
ANLYS_SUBDIR = "Resonance_test2"

PHI_COUNT = 40
PHI_START_DEG = 9.0
CONTOUR_LEVELS = 20

PLOT_POINCARE = True
POINCARE_MARKER_SIZE = 0.5
POINCARE_MARKER_COLOR = "k"


def analysis_directory(value):
    """Accept a run name, a project-relative output/RUN path, or an absolute path."""
    path = Path(value).expanduser()
    if not path.is_absolute() and path.parts and path.parts[0] == "output":
        path = Path(_PROJECT_ROOT) / path
    return str(path)


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="Plot cyclotron harmonics, UHR, and the Podoba field reference on saved Poincare planes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("run", nargs="?", type=analysis_directory,
                        help="Run name, output/RUN path, or absolute run directory.")
    parser.add_argument("--analysis-dir", dest="ANLYS_DIR", type=analysis_directory,
                        help=f"Alternative to the positional run. If neither is given, use {ANLYS_DIR}.")
    options = (
        ("--output-subdir", "ANLYS_SUBDIR", str, "Plot subdirectory under the run's plots/ directory."),
        ("--lcfs-analysis-dir", "LCFS_ANLYS_DIR", analysis_directory, "Separate source run for Poincare data/log; otherwise use the plotting run."),
        ("--lcfs-index", "LCFS_INDEX", int, "Zero-based reference surface; omitted uses the log's LCFS."),
        ("--rf-frequency-hz", "RF_FREQUENCY_HZ", float, "Injected microwave frequency [Hz]."),
        ("--ne-lcfs-m3", "NE_LCFS_M3", float, "Electron density at/inside the reference surface [m^-3]."),
        ("--decay-length-m", "DENSITY_DECAY_LENGTH_M", float, "Exponential SOL density decay length [m]."),
        ("--podoba-fraction", "PODOBA_B_CE_FRACTION", float, "Reference field as a fraction of B_ce."),
        ("--phi-count", "PHI_COUNT", int, "Number of equally spaced planes from phi-start-deg through 360; 1 selects only the start plane."),
        ("--phi-start-deg", "PHI_START_DEG", float, "First computational toroidal angle [deg]; all requested planes must be saved integer-degree planes."),
        ("--contour-levels", "CONTOUR_LEVELS", int, "Number of filled magnetic-field contour levels."),
        ("--poincare-marker-size", "POINCARE_MARKER_SIZE", float, "Poincare point marker size."),
        ("--poincare-marker-color", "POINCARE_MARKER_COLOR", str, "Poincare point color."),
    )
    for option, key, converter, help_text in options:
        parser.add_argument(option, dest=key, type=converter, default=globals()[key], help=help_text)
    parser.add_argument("--harmonics", dest="HARMONICS", type=int, nargs="+", default=HARMONICS,
                        help="Cyclotron harmonic orders; 1 is the fundamental.")
    parser.add_argument("--poincare", dest="PLOT_POINCARE", action=argparse.BooleanOptionalAction,
                        default=PLOT_POINCARE, help="Overlay saved Poincare points.")
    parser.add_argument("--poincare-field-settings", dest="USE_POINCARE_FIELD_SETTINGS",
                        action=argparse.BooleanOptionalAction, default=USE_POINCARE_FIELD_SETTINGS,
                        help="Read coil settings from the Poincare log; disable to use manual settings.")
    manual = parser.add_argument_group("manual field settings (require --no-poincare-field-settings)")
    for option, key, converter, units in (
        ("--current-tor", "CURRENT_TOR", float, "[kA]"),
        ("--current-hel", "CURRENT_HEL", float, "[kA]"),
        ("--config-tor", "CONFIG_TOR", str, "configuration name"),
        ("--config-hel", "CONFIG_HEL", str, "configuration name"),
    ):
        manual.add_argument(option, dest=key, type=converter,
                            help=f"Manual {key} {units}; if omitted, use script setting {globals()[key]}.")
    manual.add_argument("--error-field", dest="ENABLE_ERRFIELD", action=argparse.BooleanOptionalAction,
                        help=f"Manual error field; if omitted, use script setting {ENABLE_ERRFIELD}.")
    args = vars(parser.parse_args(argv))
    run = args.pop("run")
    if run is not None and args["ANLYS_DIR"] is not None:
        parser.error("Specify either the positional run or --analysis-dir, not both.")
    args["ANLYS_DIR"] = run or args["ANLYS_DIR"] or ANLYS_DIR
    for key in ("CURRENT_TOR", "CURRENT_HEL", "CONFIG_TOR", "CONFIG_HEL", "ENABLE_ERRFIELD"):
        if args[key] is None:
            del args[key]
        elif args["USE_POINCARE_FIELD_SETTINGS"]:
            parser.error("Manual field overrides require --no-poincare-field-settings.")
    return args


def density_from_lcfs_distance(distance_m, ne_lcfs_m3, decay_length_m):
    """Flat core, exponential SOL; distance is positive outside the LCFS."""
    if not np.isfinite(ne_lcfs_m3) or ne_lcfs_m3 < 0:
        raise ValueError("NE_LCFS_M3 must be finite and nonnegative.")
    if not np.isfinite(decay_length_m) or decay_length_m <= 0:
        raise ValueError("DENSITY_DECAY_LENGTH_M must be finite and positive.")
    return ne_lcfs_m3 * np.exp(-np.maximum(distance_m, 0.0) / decay_length_m)


def electron_frequencies_hz(b_magnitude, ne_m3):
    """Return local cold-plasma cyclotron and upper-hybrid frequencies [Hz]."""
    f_ce = elementary_charge * np.asarray(b_magnitude) / (2.0 * np.pi * electron_mass)
    f_pe_squared = np.asarray(ne_m3) * elementary_charge**2 / (
        epsilon_0 * electron_mass * (2.0 * np.pi)**2)
    return f_ce, np.sqrt(f_ce**2 + f_pe_squared)


def density_on_plane(rr, tt, boundary):
    """Use in-plane distance to the saved LCFS; this is not a 3D distance."""
    points = np.column_stack(((rr * np.cos(tt)).ravel(), (rr * np.sin(tt)).ravel()))
    distance = minimum_boundary_distance(points, boundary)
    inside = PlotPath(np.vstack((boundary, boundary[0]))).contains_points(points)
    distance[inside] = 0.0
    return density_from_lcfs_distance(distance, NE_LCFS_M3,
                                     DENSITY_DECAY_LENGTH_M).reshape(rr.shape)


def resolve_lcfs_index(requested_index, settings):
    index = settings.get("LCFS_INDEX") if requested_index is None else requested_index
    if index is None:
        raise ValueError("No LCFS index found in Poincare log; set LCFS_INDEX explicitly.")
    if not np.isfinite(index) or index < 0 or int(index) != index:
        raise ValueError("LCFS_INDEX must be a nonnegative integer or None.")
    return int(index)


def load_lcfs_plane(analysis_dir, phi_deg, index):
    """Load the exact saved plane, allowing the equivalent 000/360 filenames."""
    if not np.isclose(phi_deg, round(phi_deg), rtol=0.0, atol=1e-8):
        raise ValueError(f"Requested plane {phi_deg:g} deg is not an integer saved plane.")
    plane = int(round(phi_deg)) % 360
    plane_dir = Path(_PROJECT_ROOT) / "output" / analysis_dir / "data" / "Poincare"
    if plane == 0 and not (plane_dir / "Poincare_000.npy").is_file():
        plane = 360
    return load_lcfs_boundary(analysis_dir, plane, index)


def contour_levels(data, nlevels):
    data_min = float(np.nanmin(data))
    data_max = float(np.nanmax(data))
    if np.isclose(data_min, data_max):
        pad = max(abs(data_min) * 0.01, 1.0e-6)
        data_min -= pad
        data_max += pad
    return np.linspace(data_min, data_max, nlevels)


def load_poincare_data(poincare_path):
    radtheta_pts = np.load(poincare_path, mmap_mode="r")

    num_sets = radtheta_pts.shape[0]
    point_total = np.zeros(num_sets, dtype=int)
    for i in range(num_sets):
        these_radtheta_pts = radtheta_pts[i]
        point_total[i] = np.sum(~np.isnan(these_radtheta_pts).all(axis=0))

    return radtheta_pts, point_total


def overlay_poincare_points(ax, radtheta_pts, point_total):
    if radtheta_pts is None or point_total is None:
        return

    num_sets = len(radtheta_pts)
    for i in range(num_sets):
        ax.scatter(radtheta_pts[i][0][:point_total[i]], radtheta_pts[i][1][:point_total[i]],
                    marker='.', s=POINCARE_MARKER_SIZE, c=POINCARE_MARKER_COLOR,
                    linewidths=0.0, zorder=5)

 
def plot_resonance_xsections(simIO, b_hidra, b_magnitude,
    r_grid, theta_grid, phi_grid, toroidal_current, helical_current, levels,
    lcfs_planes, lcfs_index):

    rr, tt = np.meshgrid(r_grid, theta_grid)

    wrapped_theta = np.concatenate((tt, tt[0:1] + 2.0 * np.pi))
    wrapped_radius = np.concatenate((rr, rr[-1:]))
    filled_levels = contour_levels(b_magnitude, levels)
    harmonic_colors = ("magenta", "orange", "red", "cyan")
    b_ce_t = 2.0 * np.pi * electron_mass * RF_FREQUENCY_HZ / elementary_charge
    reference_b_t = PODOBA_B_CE_FRACTION * b_ce_t

    for k, phi_comp in enumerate(phi_grid):
        boundary, poincare_path = lcfs_planes[k]
        ne_m3 = density_on_plane(rr, tt, boundary)
        plot_data = b_magnitude[:, :, k].T
        wrapped_data = np.concatenate((plot_data, plot_data[0:1, :]), axis=0)
        f_ce, f_uh = electron_frequencies_hz(plot_data, ne_m3)

        fig = plt.figure(figsize=(7.2, 6.8))
        ax = fig.add_subplot(111, polar=True)

        contourf = ax.contourf(wrapped_theta.T, wrapped_radius.T, wrapped_data.T,
            levels=filled_levels, cmap="viridis", extend="both")

        handles = []
        rf_ghz = RF_FREQUENCY_HZ / 1.0e9
        layers = []
        for i, harmonic in enumerate(HARMONICS):
            name = "Fundamental" if harmonic == 1 else f"Harmonic {harmonic}"
            label = f"{name}: f_ce = {rf_ghz / harmonic:.3f} GHz"
            layers.append((harmonic * f_ce / 1.0e9, rf_ghz, label,
                           harmonic_colors[i % len(harmonic_colors)], "-"))
        layers.append((f_uh / 1.0e9, rf_ghz, f"UHR: f_UH = {rf_ghz:.3f} GHz", "white", "--"))
        layers.append((f_ce / 1.0e9, PODOBA_B_CE_FRACTION * rf_ghz,
                       f"Podoba ref.: B = {PODOBA_B_CE_FRACTION:g} B_ce ({reference_b_t * 1e3:.2f} mT)",
                       "cyan", "-."))
        for frequency, target_ghz, label, color, linestyle in layers:
            # A constant field equal to the target fills the plane, not a line.
            if float(np.nanmin(frequency)) < target_ghz < float(np.nanmax(frequency)):
                wrapped_frequency = np.concatenate((frequency, frequency[0:1]), axis=0)
                ax.contour(wrapped_theta.T, wrapped_radius.T, wrapped_frequency.T,
                           levels=[target_ghz], colors=[color], linestyles=linestyle,
                           linewidths=1.4, zorder=6)
                handles.append(Line2D([], [], color=color, linestyle=linestyle, label=label))
            else:
                simIO.log.info(f"No contour for {label} at phi_c={np.degrees(phi_comp):.0f} deg.")

        closed_boundary = np.vstack((boundary, boundary[0]))
        boundary_theta = np.unwrap(np.arctan2(closed_boundary[:, 1], closed_boundary[:, 0]))
        ax.plot(boundary_theta, np.linalg.norm(closed_boundary, axis=1),
                color="black", linestyle=":", linewidth=1.2, zorder=6)
        handles.append(Line2D([], [], color="black", linestyle=":",
                              label=f"Density reference: saved surface {lcfs_index} (zero-based)"))
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.45, 0.02),
                   fontsize=8, facecolor="0.8", framealpha=1.0)

        if PLOT_POINCARE:
            radtheta_pts, point_total = load_poincare_data(poincare_path)
            overlay_poincare_points(ax, radtheta_pts, point_total)

        ax.set_rmax(b_hidra.r_max)
        ax.set_rticks(np.arange(0.0, b_hidra.r_max, 0.02))
        ax.yaxis.set_tick_params(labelsize=5)
        ax.grid(linewidth=0.25, linestyle=":", color="k")

        cbar = fig.colorbar(contourf, ax=ax, pad=0.12)
        cbar.set_label(r"$|B|$ [T]")

        phi_phys = (phi_comp + np.radians(198.0)) % (2.0 * np.pi)
        title_text = (f"$\\phi_{{phy}}$={np.degrees(phi_phys):02.0f}$\\degree$ CW from North Split ($\\phi_c$={np.degrees(phi_comp):02.0f}$\\degree)$\n"
            f"$I_t$={toroidal_current * 1000.0:4.0f} A, $I_h$={helical_current * 1000.0:4.0f} A, "
            f"$f_{{RF}}$={rf_ghz:.3f} GHz\n"
            f"$n_{{e,LCFS}}$={NE_LCFS_M3:.2e} m$^{{-3}}$, "
            f"$\\lambda_n$={DENSITY_DECAY_LENGTH_M * 100:.2f} cm (flat core, exponential SOL)")
        ax.set_title(title_text, loc="left", fontsize=8, pad=30)

        # Reserve room for the multiline polar title and resonance legend.
        fig.subplots_adjust(left=0.08, right=0.88, bottom=0.23, top=0.80)
        plot_name = f"Bmag_resonance_phi={np.degrees(phi_comp):02.0f}.png"
        simIO.saveFig(f"{ANLYS_SUBDIR}/{plot_name}")
        plt.close(fig)


def plotResonance(input_params=None):
    ## LOAD INPUT PARAMETERS
    if input_params is not None:
        print(f'{input_params.keys()=}')
        for key, value in input_params.items():
            print(f'{key}: {value}')
            globals()[str(key)] = value

    if not np.isfinite(RF_FREQUENCY_HZ) or RF_FREQUENCY_HZ <= 0:
        raise ValueError("RF_FREQUENCY_HZ must be finite and positive.")
    if not HARMONICS or any(not np.isfinite(s) or s < 1 or int(s) != s for s in HARMONICS):
        raise ValueError("HARMONICS must contain positive integer orders (1 is fundamental).")
    if not np.isfinite(PODOBA_B_CE_FRACTION) or PODOBA_B_CE_FRACTION <= 0:
        raise ValueError("PODOBA_B_CE_FRACTION must be finite and positive.")
    if not isinstance(PHI_COUNT, (int, np.integer)) or PHI_COUNT < 1:
        raise ValueError("PHI_COUNT must be a positive integer.")
    if not np.isfinite(PHI_START_DEG) or not 0 <= PHI_START_DEG <= 360:
        raise ValueError("PHI_START_DEG must lie between 0 and 360 degrees.")
    if not isinstance(CONTOUR_LEVELS, (int, np.integer)) or CONTOUR_LEVELS < 2:
        raise ValueError("CONTOUR_LEVELS must be an integer of at least 2.")
    if not np.isfinite(POINCARE_MARKER_SIZE) or POINCARE_MARKER_SIZE < 0:
        raise ValueError("POINCARE_MARKER_SIZE must be finite and nonnegative.")
    density_from_lcfs_distance(0.0, NE_LCFS_M3, DENSITY_DECAY_LENGTH_M)
    lcfs_analysis_dir = LCFS_ANLYS_DIR or ANLYS_DIR
    settings = (load_poincare_settings(lcfs_analysis_dir)
                if LCFS_INDEX is None or USE_POINCARE_FIELD_SETTINGS else {})
    lcfs_index = resolve_lcfs_index(LCFS_INDEX, settings)
    field_keys = ("CURRENT_TOR", "CURRENT_HEL", "CONFIG_TOR", "CONFIG_HEL", "ENABLE_ERRFIELD")
    field = {key: settings[key] if USE_POINCARE_FIELD_SETTINGS else globals()[key]
             for key in field_keys}
    phi_grid = np.linspace(np.radians(PHI_START_DEG), 2.0 * np.pi, PHI_COUNT)
    # Fail before field interpolation/output creation if a requested surface is unavailable.
    lcfs_planes = [load_lcfs_plane(lcfs_analysis_dir, np.degrees(phi), lcfs_index)
                   for phi in phi_grid]

    ## DATA AND PLOTS *WILL* BE OVERWRITTEN IF THE DIRECTORY ALREADY EXISTS!!
    simIO = IOHandler(ANLYS_DIR)
    simIO.startLog()
    simIO.createSubDir(ANLYS_SUBDIR)
    simIO.log.info(f"Magnetic-field settings (from Poincare log={USE_POINCARE_FIELD_SETTINGS}): {field}")
    simIO.log.info(f"RF frequency [Hz]: {RF_FREQUENCY_HZ}; cyclotron harmonic orders: {HARMONICS}")
    reference_b_t = (PODOBA_B_CE_FRACTION * 2.0 * np.pi * electron_mass
                     * RF_FREQUENCY_HZ / elementary_charge)
    simIO.log.info(f"Podoba reference: B = {PODOBA_B_CE_FRACTION:g} B_ce = {reference_b_t:.8f} T")
    simIO.log.info(f"LCFS source: {lcfs_analysis_dir}; selected surface index: {lcfs_index}; "
                   f"logged LCFS index: {settings.get('LCFS_INDEX')}; "
                   f"ne at/inside LCFS [m^-3]: {NE_LCFS_M3}; "
                   f"SOL exponential decay length [m]: {DENSITY_DECAY_LENGTH_M} (poloidal distance)")
    simIO.log.info(f"Analysis directory: {ANLYS_DIR}, Analysis subdirectory: {ANLYS_SUBDIR}")

    ## DEFINE MESH AND LOAD MAGNETIC FIELD
    b_hidra = Mesh(R0=0.72, a=0.19)
    b_hidra.loadCartesianField(coilCurrent=field["CURRENT_TOR"], errField=field["ENABLE_ERRFIELD"],
                              att_mult=field["CONFIG_TOR"])
    b_hidra.set_nonPer_errField()
    b_hidra.addFieldPerturbation(coilCurrent=field["CURRENT_HEL"], att_mult=field["CONFIG_HEL"])

    mesh_nr = int(b_hidra.nr // 2 + 1)
    mesh_ntheta = int(b_hidra.ntheta / 2)
    r_grid = np.linspace(b_hidra.r_min * 2, b_hidra.r_max, mesh_nr)
    theta_grid = np.linspace(0.0, 2.0 * np.pi, mesh_ntheta, endpoint=False)


    print("Calculating overall B-field magnitude...")
    mesh_size = (r_grid.size, theta_grid.size, phi_grid.size)
    b_magnitude = np.zeros(mesh_size)
    for j, theta in enumerate(theta_grid):
        for k, phi in enumerate(phi_grid):
            for i, r in enumerate(r_grid):
                bxyz, _ = b_hidra.interpField(np.asarray([r, theta, phi]), Cart=False)
                b_magnitude[i, j, k] = np.linalg.norm(bxyz)
    print("Fields calculated.")


    plot_resonance_xsections(simIO, b_hidra, b_magnitude,
        r_grid, theta_grid, phi_grid,
        field["CURRENT_TOR"], field["CURRENT_HEL"], CONTOUR_LEVELS, lcfs_planes, lcfs_index)
    
    print(f"Saved plots in {Path(simIO.plot_dir) / ANLYS_SUBDIR}")



if __name__ == "__main__":
    plotResonance(parse_arguments())
