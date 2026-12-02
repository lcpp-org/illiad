"""O-point estimates from shrinking, accepted straight-angle island loops."""

import hashlib
import json
from pathlib import Path

import numpy as np
from matplotlib.path import Path as PlotPath
from scipy.optimize import linear_sum_assignment

TAU = 2*np.pi


def extrapolate_o_point(areas, centres, errors, uncertainty_floor):
    """Zero-area intercept and conservative sensitivity scale, in metres.

    Inputs are ordered from smallest to largest nested loop. The scale is not
    a confidence interval: it includes fit error and changes when loops are omitted.
    """
    areas, centres, errors = map(np.asarray, (areas, centres, errors))
    if (len(areas) < 3 or centres.shape != (len(areas), 2)
            or errors.shape != areas.shape or not np.isfinite(centres).all()
            or not np.isfinite(areas).all() or not np.isfinite(errors).all()
            or np.any(areas <= 0) or np.any(errors < 0)
            or not np.isfinite(uncertainty_floor) or uncertainty_floor <= 0
            or np.any(np.diff(areas) <= 0) or areas[-1]/areas[0] < 1.25):
        raise ValueError('Need at least three distinct nested loop areas spanning a factor of 1.25')
    design = np.column_stack((np.ones(len(areas)), areas/areas[-1]))
    fit = np.linalg.lstsq(design, centres, rcond=None)[0]
    residual = centres-design@fit
    intercept_error = np.sqrt(np.sum(residual**2, axis=0)/(len(areas)-2)
                              * np.linalg.inv(design.T@design)[0, 0])
    subsets = [np.arange(n) for n in range(3, len(areas))]
    if len(areas) > 3:
        subsets += [np.delete(np.arange(len(areas)), i) for i in range(len(areas))]
    variants = [np.linalg.lstsq(design[ids], centres[ids], rcond=None)[0][0]
                for ids in subsets]
    sensitivity = max((float(np.linalg.norm(v-fit[0])) for v in variants), default=0.)
    sigma = max(uncertainty_floor, float(errors.max()),
                float(np.linalg.norm(intercept_error)), sensitivity)
    return fit[0], sigma, dict(intercept_standard_error_xy_m=intercept_error.tolist(),
                               subset_sensitivity_m=sensitivity,
                               subset_intercepts_xy_m=[v.tolist() for v in variants])


def straight_angle_o_points(path, phi, chains, reference, max_loops=5,
                            uncertainty_floor=5e-5):
    """Use accepted, spatially matched nested loops; verify against raw crossings.

    Saved coefficients use [constant, all cosines, all sines]. Older coordinate
    files lack a source-array hash, so reproduce their chronological fit residuals.
    """
    if max_loops < 3 or not np.isfinite(uncertainty_floor) or uncertainty_floor <= 0:
        raise ValueError('O-point correction needs >=3 loops and a positive uncertainty floor')
    path = Path(path)
    diagnostic_path = path.with_name('diagnostics.json')
    diagnostics = json.loads(diagnostic_path.read_text())
    planes = [p for p in diagnostics['planes'] if p['phi_deg'] == phi]
    if len(planes) != 1:
        raise ValueError('Straight-angle diagnostics must contain exactly one matching plane')
    rows = {(r['surface'], r.get('lobe')): r for r in planes[0]['surfaces']
            if r['status'] == 'accepted'}
    m = len(reference)
    candidates = [[] for _ in range(m)]
    rejected = []
    with np.load(path, allow_pickle=False) as saved:
        if float(saved['phi_deg']) != phi:
            raise ValueError('Straight-angle coordinates belong to a different phi plane')
        keys, coefficients = saved['surface_lobe'], saved['coefficients']
        if (keys.ndim != 2 or keys.shape[1] != 3 or coefficients.ndim != 3
                or coefficients.shape[0] != len(keys) or coefficients.shape[2] != 2
                or coefficients.shape[1] % 2 != 1 or not np.isfinite(coefficients).all()
                or len(np.unique(keys, axis=0)) != len(keys)):
            raise ValueError('Invalid straight-angle coefficient records')
        modes = (coefficients.shape[1]-1)//2

        def basis(angle):
            phase = np.asarray(angle)[..., None]*np.arange(1, modes+1)
            return np.concatenate((np.ones(phase.shape[:-1]+(1,)),
                                   np.cos(phase), np.sin(phase)), axis=-1)

        grid_basis = basis(np.linspace(0, TAU, max(512, 32*modes), endpoint=False))
        direction = diagnostics['options'].get('SL_TOROIDAL_DIRECTION', 1)
        delta = (direction*(phi-diagnostics['launch_phi_deg']) % 360)/360
        if np.isclose(delta, 0):
            delta = 1.
        for surface in sorted(chains):
            ids = np.flatnonzero((keys[:, 0] == surface) & (keys[:, 1] == m))
            if len(ids) != m:
                rejected.append(dict(surface=surface, reason='Incomplete accepted island chain'))
                continue
            # Saved lobe labels and raw groups can use different angular branch cuts.
            _, assignment = linear_sum_assignment(np.linalg.norm(
                coefficients[ids, 0, None, :]-reference[None, :, :], axis=-1))
            groups, raw_centres = chains[surface]
            _, raw_assignment = linear_sum_assignment(np.linalg.norm(
                coefficients[ids, 0, None, :]-raw_centres[None, :, :], axis=-1))
            for i, lobe, raw_index in zip(ids, assignment, raw_assignment):
                coeff = coefficients[i]
                row = rows.get((surface, int(keys[i, 2])))
                if row is None or row.get('subsets') != m:
                    raise ValueError('Straight-angle NPZ and acceptance diagnostics disagree')
                count = int(row['sample_count'])
                if count < 3 or not np.isfinite([row['fit_rms_m'], row['validation_rms_m']]).all():
                    raise ValueError('Invalid straight-angle sample count or fit diagnostics')
                points = groups[raw_index][:count]
                phase = (TAU*row['frequency_per_return']*(np.arange(count)
                         +(row['crossing_offset']+delta)/m)-row['phase_origin_rad'])
                if len(points) != count:
                    raise ValueError('Straight-angle sample count does not match saved crossings')
                rms = float(np.sqrt(np.mean(np.sum((basis(phase)@coeff-points)**2, axis=1))))
                if not np.isclose(rms, row['fit_rms_m'], rtol=.02, atol=1e-9):
                    raise ValueError(f'Straight-angle fit does not match raw crossings on surface {surface}')
                a, b = coeff[1:modes+1], coeff[modes+1:]
                area = float(abs(np.pi*np.sum(np.arange(1, modes+1)
                             *(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]))))
                candidates[lobe].append(dict(surface=surface, saved_lobe=int(keys[i, 2]),
                    area_m2=area, centre_xy_m=coeff[0].tolist(), curve=grid_basis@coeff,
                    error_m=max(rms, row['validation_rms_m'])))
    estimates, sigmas, records = [], [], []
    for lobe, loops in enumerate(candidates):
        selected = []
        for loop in sorted(loops, key=lambda entry: entry['area_m2']):
            polygon = PlotPath(np.vstack((loop['curve'], loop['curve'][0])), closed=True)
            if (loop['area_m2'] <= 0 or not polygon.contains_point(loop['centre_xy_m'])
                    or (selected and not polygon.contains_points(selected[-1]['curve']).all())):
                rejected.append(dict(surface=loop['surface'], lobe=lobe,
                                     reason='Loop failed sampled nesting/centre containment check'))
                continue
            selected.append(loop)
            if len(selected) == max_loops:
                break
        try:
            estimate, sigma, sensitivity = extrapolate_o_point(
                [p['area_m2'] for p in selected], [p['centre_xy_m'] for p in selected],
                [p['error_m'] for p in selected], uncertainty_floor)
        except ValueError as exc:
            raise ValueError(f'O-point {lobe}: {exc}') from exc
        smallest = selected[0]['curve']
        if not PlotPath(np.vstack((smallest, smallest[0])), closed=True).contains_point(estimate):
            raise ValueError(f'Extrapolated O-point {lobe} lies outside its smallest accepted loop')
        estimates.append(estimate)
        sigmas.append(sigma)
        records.append(dict(lobe=lobe, estimate_xy_m=estimate.tolist(), uncertainty_m=sigma,
                            loops=[{k: v for k, v in p.items() if k != 'curve'} for p in selected],
                            **sensitivity))
    report = dict(method='straight_angle_zero_area', source=str(path.resolve()),
                  source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  diagnostics_source=str(diagnostic_path.resolve()),
                  diagnostics_sha256=hashlib.sha256(diagnostic_path.read_bytes()).hexdigest(),
                  uncertainty_floor_m=uncertainty_floor, max_loops=max_loops,
                  lobes=records, rejected=rejected,
                  uncertainty_kind='Conservative sensitivity scale, not a confidence interval')
    return np.asarray(estimates), np.asarray(sigmas), report
