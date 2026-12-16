"""Optional v2 straight-angle data and diagnostics for a reconstructed profile."""

import json

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.path import Path as PolygonPath
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree

from .._plot_style import SCIENTIFIC_STYLE, save_figure
from ..poincare import launch_grid_positions, launch_seeds
from ..utilities.coordtrans import RTP_to_XYZ_many
from .straight_angle import TAU, basis, fit_xy, reconstruct


def _xy(polar):
    theta, radius = polar.T
    return radius[:, None] * np.column_stack((np.cos(theta), np.sin(theta)))


def crossing_turns(size, forward, delta):
    """Index chronological hits in forward toroidal turns relative to launch.

    Delta is the signed, unwrapped plane minus launch angle in turns. The
    strict bounds mirror the crossing writer, including the missing zero hit.
    """
    first_forward = int(np.floor(-delta)) + 1
    first_reverse = int(np.ceil(-delta)) - 1
    reverse = size - forward
    return np.r_[np.arange(first_reverse - reverse + 1, first_reverse + 1),
                 np.arange(first_forward, first_forward + forward)]


class StraightAngleOutput:
    """Fit one shared return frequency and phase gauge per resolved chart."""

    def __init__(self, paths, calc, settings, sampling, nplanes):
        self.calc = calc
        self.modes = settings["SL_MODES"]
        self.tolerance = settings["SL_MAX_REL_ERROR"]
        self.regularization = settings["SL_REGULARIZATION"]
        self.levels = np.linspace(0, TAU, settings["SL_NTHETA"], endpoint=False)
        self.grid = np.linspace(0, TAU, max(2048, 64*self.modes), endpoint=False)
        self.design = basis(self.grid, self.modes)
        self.frequencies = {}
        self.origins = {}
        self.plotted = set()
        self.complete = None
        self.data = paths.data / "straight_angle"
        self.plots = paths.plots / "straight_angle" if settings.get("PLOT_STRAIGHT_ANGLE") else None
        self.data.mkdir()
        if self.plots is not None:
            self.plots.mkdir()
        field = calc.field
        seeds = launch_seeds(sampling)
        self.nplanes = nplanes
        self.launch_grid = launch_grid_positions(seeds, field.R0, nplanes)
        self.launch_phi = self.launch_grid * TAU/nplanes
        directions = []
        for point, phi in zip(RTP_to_XYZ_many(seeds, field.R0), self.launch_phi, strict=True):
            bx, by, _ = field.interpField(point)[0]
            directions.append(np.sign(-bx*np.sin(phi) - by*np.cos(phi)))
        self.direction = np.asarray(directions)
        self.report = dict(method="Predebon return map with Fourier refinement and q-return island charts",
                           options={k: settings[k] for k in ("SL_MODES", "SL_NTHETA", "SL_REGULARIZATION",
                                                           "SL_MAX_REL_ERROR")},
                           launch_phi_deg=float(sampling["IC_PHI_DEG"]),
                           toroidal_convention="Computational phi increases clockwise. Phase increases in forward trace order.",
                           island_identity="lobe is the flux reconstruction slot; return_offset tracks a chart between planes.",
                           planes=[])

    def __call__(self, phi_index, plane, subsets, iota, rational_iota):
        calc = self.calc
        phi = float(calc.phi_gens[phi_index])
        grid_plane = round(phi * self.nplanes / 360)
        report = dict(phi_deg=phi, surfaces=[])
        records, coefficients, points, traces, curves = [], [], [], [], {}
        complete = set()
        for surface in range(calc.lcfs_index, len(plane)):
            q = len(subsets[surface])
            row = dict(surface=surface, subsets=q, global_iota=_finite(iota[surface]),
                       rational_iota=_finite(rational_iota[surface]))
            if surface == len(plane)-1:
                report["surfaces"].append(dict(row, status="skipped", reason="Magnetic axis reference"))
                continue
            finite = np.isfinite(plane[surface]).all(axis=0)
            direction = self.direction[surface]
            reason = None
            if not calc.valid_surfs[surface, phi_index]:
                reason = "Geometric surface failed flux reconstruction"
            elif np.any(finite & np.maximum.accumulate(~finite)):
                reason = "Missing crossing indices"
            elif not np.isfinite(direction) or direction == 0:
                reason = "Undefined toroidal direction at launch"
            if reason is not None:
                report["surfaces"].extend(dict(row, lobe=lobe, status="rejected", reason=reason)
                                          for lobe in range(q))
                continue
            polar, forward, seed = calc.ordered_crossings(plane[surface], surface, phi)
            delta = direction * (grid_plane - self.launch_grid[surface]) / self.nplanes
            turns = crossing_turns(len(polar), forward, delta)
            reverse = len(polar) - forward
            omitted = reverse if seed is not None and 0 < forward < len(polar) else None
            slots = calc.crossing_slots(len(polar), omitted)
            xy = _xy(polar)
            centers = _xy(calc.centers_array[surface, phi_index, :q])
            accepted = 0
            for lobe in range(q):
                hits = slots % q == lobe
                data, integers = xy[hits], turns[hits]
                entry = dict(row, lobe=lobe, axis_xy_m=centers[lobe].tolist())
                report["surfaces"].append(entry)
                try:
                    if not len(data) or np.any(np.diff(integers) % q):
                        raise ValueError("Crossing slots disagree with the toroidal return indices")
                    coeff, diag, origin, reference_phi = self._fit(
                        surface, q, phi, data, integers, delta, centers[lobe])
                except ValueError as exc:
                    entry.update(status="rejected", reason=str(exc))
                    continue
                freq = diag["frequency_per_return"]
                return_offset = int(integers[0] % q)
                phase = (TAU * freq * (integers + delta) / q - origin) % TAU
                entry.update(status="accepted", return_offset=return_offset,
                             iota_sl=float(direction * freq / q), phase_origin_rad=origin,
                             reference_phi_deg=reference_phi, **diag)
                records.append(entry)
                coefficients.append(coeff)
                points.append(basis(self.levels, self.modes) @ coeff)
                traces.append(np.column_stack((direction*(integers + delta), phase)))
                if self.plots is not None:
                    curve = self.design @ coeff
                    curves.setdefault((q, return_offset), {})[surface] = (points[-1], curve)
                    kind = "island" if q > 1 else "nested"
                    if kind not in self.plotted:
                        self._plot_trace(kind, phi, entry, data, curve, direction*(integers + delta), phase)
                        self.plotted.add(kind)
                accepted += 1
            if accepted == q:
                complete.add((surface, q))
        self.complete = complete if self.complete is None else self.complete & complete
        self.report["planes"].append(report)
        self._save_plane(phi_index, phi, records, coefficients, points, traces)
        if self.plots is not None:
            self._plot_plane(phi_index, phi, curves)
        calc.log.info("Straight angle at %g deg: %d accepted charts, %d rejected", phi, len(records),
                      sum(row["status"] == "rejected" for row in report["surfaces"]))

    def _fit(self, surface, q, phi, data, integers, delta, center):
        key = (surface, q)
        offset = (*key, int(integers[0] % q))
        indices = (integers - integers[0]) / q
        coeff, diag = reconstruct(data, modes=self.modes, regularization=self.regularization,
                                  tolerance=self.tolerance, frequency=self.frequencies.get(key),
                                  axis_xy=center, indices=indices)
        freq = diag["frequency_per_return"]
        initial = TAU * freq * (integers[0] + delta) / q
        if offset not in self.origins:
            peak = self.grid[np.argmax((self.design @ coeff)[:, 0])]
            step = self.grid[1]
            optimum = minimize_scalar(lambda angle: -float((basis(angle, self.modes) @ coeff)[0]),
                                      bounds=(peak - step, peak + step), method="bounded")
            self.origins[offset] = (float((optimum.x + initial) % TAU), phi)
        origin, ref_phi = self.origins[offset]
        coeff = fit_xy((TAU * freq * indices + initial - origin) % TAU,
                       data, self.modes, self.regularization)
        self.frequencies[key] = freq
        return coeff, diag, origin, ref_phi

    def _save_plane(self, index, phi, rows, coefficients, points, traces):
        trace = np.concatenate(traces) if traces else np.empty((0, 2))
        np.savez_compressed(
            self.data / f"Coordinates_{index:04d}.npz", phi_deg=phi, major_radius_m=self.calc.field.R0,
            theta_sl=self.levels, surface_lobe=np.array(
                [(r["surface"], r["subsets"], r["lobe"]) for r in rows], dtype=int).reshape(-1, 3),
            coefficients=np.asarray(coefficients).reshape(-1, 2*self.modes+1, 2),
            coordinate_points=np.asarray(points).reshape(-1, len(self.levels), 2),
            return_offset=np.array([r["return_offset"] for r in rows], dtype=int),
            frequency_per_return=np.array([r["frequency_per_return"] for r in rows]),
            global_iota=np.array([r["global_iota"] for r in rows], dtype=float),
            rational_iota=np.array([r["rational_iota"] for r in rows], dtype=float),
            iota_sl=np.array([r["iota_sl"] for r in rows]),
            phase_origin_rad=np.array([r["phase_origin_rad"] for r in rows]),
            sample_offsets=np.r_[0, np.cumsum([len(t) for t in traces], dtype=int)],
            toroidal_turns=trace[:, 0], crossing_theta_sl=trace[:, 1])

    @plt.rc_context(SCIENTIFIC_STYLE)
    def _plot_plane(self, index, phi, curves):
        fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
        vessel = self.calc.field.a
        ax.add_patch(Circle((0, 0), vessel, fill=False, lw=1))
        geometry = self.calc.flat_point_meshes
        loops = self.calc.lcfs_flat_point[index] if geometry is None else geometry[:, index]
        for loop in loops.reshape(-1, self.calc.ntheta, 2):
            if np.isfinite(loop).all():
                ax.plot(*_xy(np.vstack((loop, loop[0]))).T, color="0.8", lw=.55)
        for (q, _), charts in curves.items():
            lines = np.full((2*self.calc.nsurfaces, len(self.levels), 2), np.nan)
            for surface, (values, curve) in charts.items():
                ax.plot(*np.vstack((curve, curve[0])).T, color="0.40", lw=.65)
                lines[2*surface] = values
                if surface-1 in charts:
                    previous, previous_curve = charts[surface-1]
                    if (PolygonPath(previous_curve).contains_points(curve, radius=1e-8).all()
                            or PolygonPath(curve).contains_points(previous_curve, radius=1e-8).all()):
                        lines[2*surface-1] = (values + previous) / 2
            angle_lines = lines.transpose(1, 0, 2)
            if q > 1:
                levels = np.linspace(0, len(self.levels), max(1, len(self.levels)//2),
                                     endpoint=False, dtype=int)
                angle_lines = angle_lines[levels]
            for xy in angle_lines:
                ax.plot(*xy.T, color="black", lw=.5, marker=".", ms=2, mew=0)
        ax.set(aspect="equal", xlabel=r"$R-R_0$ (m)", ylabel="$Z$ (m)",
               xlim=(-1.04*vessel, 1.04*vessel), ylim=(-1.04*vessel, 1.04*vessel),
               title=fr"Straight-angle cross-section · $\phi={phi:g}^\circ$")
        if not curves:
            ax.text(.5, .5, "No reliable straight-angle charts", transform=ax.transAxes, ha="center")
        fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 360), cmap="hsv"), ax=ax,
                     shrink=.75, label=r"$\theta_{sl}$ (deg)")
        save_figure(fig, self.plots / f"Coordinates_{index:04d}.png")

    @plt.rc_context(SCIENTIFIC_STYLE)
    def _plot_trace(self, kind, phi, row, data, curve, turns, phase):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
        axis = np.asarray(row["axis_xy_m"])
        x, z = (data-axis).T
        geom = np.arctan2(z, x) % TAU
        axes[0].plot(*np.vstack((curve, curve[0])).T, color="0.3", lw=.8)
        samples = axes[0].scatter(*data.T, c=np.degrees(phase), cmap="hsv", vmin=0, vmax=360, s=5)
        axes[0].scatter(*axis, marker="+", color="black")
        axes[0].set(aspect="equal", xlabel=r"$R-R_0$ (m)", ylabel="$Z$ (m)")
        fig.colorbar(samples, ax=axes[0], shrink=.65, label=r"$\theta_{sl}$ (deg)")
        axes[1].scatter(np.degrees(phase), np.degrees(geom), s=5)
        axes[1].set(xlabel=r"$\theta_{sl}$ (deg)", ylabel="Local geometric angle (deg)")
        # Independently project observed crossings onto the sampled fitted curve.
        projected = self.grid[cKDTree(curve).query(data)[1]]
        prediction = TAU * row["iota_sl"] * turns - row["phase_origin_rad"]
        observed = projected + TAU * np.rint((prediction-projected)/TAU)
        window = slice(max(0, len(turns)-40), None)
        axes[2].plot(turns[window], prediction[window]/TAU, color="0.3", lw=.8)
        axes[2].scatter(turns[window], observed[window]/TAU, s=10, label="Projected crossings")
        axes[2].set(xlabel="Computational toroidal turns from launch", ylabel="Unwrapped straight-angle turns")
        axes[2].legend(fontsize=8)
        fig.suptitle(f'{kind.capitalize()} surface {row["surface"]}, lobe {row["lobe"]} · {phi:g}°')
        save_figure(fig, self.plots / f"{kind}_diagnostics.png")

    def finish(self):
        self.report["complete_surfaces"] = sorted(surface for surface, _ in self.complete or ())
        path = self.data / "diagnostics.json"
        path.write_text(json.dumps(self.report, indent=2, allow_nan=False) + "\n")
        return {"STRAIGHT_ANGLE_DIRECTORY": self.data.name,
                "STRAIGHT_ANGLE_DIAGNOSTICS_FILE": f"{self.data.name}/{path.name}"}


def _finite(value):
    return float(value) if np.isfinite(value) else None
