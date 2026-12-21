"""Small analytic meshes for clockwise toroidal-angle tracing."""

from types import SimpleNamespace

import numpy as np
import pytest

from illiad import poincare_solver
from illiad._poincare_angle import AngleField
from illiad.mesh import Mesh
from illiad.poincare_solver import Poincare, omitted_seed_planes, pack_plane


TAU = 2 * np.pi


def helical_mesh(slope=0., sign=1, *, nphi=8):
    """B_phi = sign, B_Z = sign * slope / R gives prescribed nodal pitch.

    Scalar pitch gives exact linear Z(phi) even after node interpolation.
    The 1e-12 m tolerance in those tests covers FP64 and solver roundoff.
    """
    mesh = Mesh(R0=1., a=0.25)
    rho = np.linspace(0, mesh.a, 9)
    theta = TAU * np.arange(1, 13) / 12
    phi = TAU * np.arange(1, nphi+1) / (5*nphi)
    radius = mesh.R0 + rho[:, None] * np.cos(theta)
    basis = np.empty((3, len(rho), len(theta), len(phi)))
    basis[0], basis[1] = -sign * np.sin(phi), -sign * np.cos(phi)
    basis[2] = sign * slope / radius[..., None]
    mesh.loadCartesianField(basis, period=(0, 1, 5), att_mult=1.)
    return mesh


def tracer(mesh, *, workers=1, **options):
    return Poincare(mesh, workers=workers, rtol=1e-10, atol=1e-12, **options)


def test_pure_toroidal_field_preserves_seed_over_default_block_boundary():
    seeds = [[0.15, 0.7, 0.], [0.04, 4., TAU]]
    result = tracer(helical_mesh()).run(seeds, 9, 7, double_line=True)
    np.testing.assert_array_equal(result.toroidal_turns, [18., 18.])
    np.testing.assert_array_equal(result.forward_counts, np.full((2, 7), 9))
    for plane in zip(*result.crossings, strict=True):
        packed = pack_plane(plane, 1.)
        assert packed.shape == (2, 2, 18) and packed.dtype == np.float64
        for row, (rho, theta, _) in zip(packed, seeds, strict=True):
            np.testing.assert_allclose(row[0], theta, rtol=0, atol=1e-12)
            np.testing.assert_allclose(row[1], rho, rtol=0, atol=1e-12)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("launch", [0., np.pi/2, TAU, 0.37, TAU - 1e-8])
def test_helical_hit_order_and_endpoints(sign, launch, monkeypatch):
    slope = 0.004
    mesh = helical_mesh(slope, sign)
    seeds = [[0.08, 0., launch]]
    for block in (3, 2):
        monkeypatch.setattr(poincare_solver, "_BLOCK_TURNS", block)
        traces = tracer(mesh, max_step_rad=0.4).trace_lines(seeds, 3, 4, double_line=True)
        for direction, trace in zip((sign, -sign), traces, strict=True):
            assert trace.reached_endpoint and trace.toroidal_turns == 3
            for i, hits in enumerate(trace.crossings):
                phi = (i + 1) * TAU / 4
                first = direction * (phi - launch) % TAU or TAU
                delta = direction * (first + TAU * np.arange(3))
                expected = np.column_stack((np.full(3, 1.08 * np.cos(phi)),
                                            np.full(3, -1.08 * np.sin(phi)), slope * delta))
                np.testing.assert_allclose(hits, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("launch,nplanes,index", [(TAU, 25, 24), (np.pi/6, 12, 0)])
def test_roundoff_at_launch_plane_excludes_seed_in_both_directions(launch, nplanes, index):
    # The XYZ round trip or the division by spacing can land one ulp below a plane.
    mesh = helical_mesh(0.004)
    seeds = [[0.08, 0., launch]]
    np.testing.assert_array_equal(omitted_seed_planes(seeds, mesh.R0, nplanes), [index])
    traces = tracer(mesh).trace_lines(seeds, 1, nplanes, double_line=True)
    for direction, trace in zip((1, -1), traces, strict=True):
        np.testing.assert_allclose(trace.crossings[index][:, 2], [direction * TAU * 0.004], atol=1e-12, rtol=0)


@pytest.mark.parametrize("hit_turn", [0., 0.04, 0.25, 1.35, 2.])
def test_reverse_wall_hit_and_double_line_lcfs(hit_turn, monkeypatch):
    monkeypatch.setattr(poincare_solver, "_BLOCK_TURNS", 1)
    slope = 0.01 / TAU
    mesh = helical_mesh(slope)
    seeds = [[mesh.a - 0.01 * hit_turn, -np.pi/2, 0.], [0.1, 0., 0.]]
    traces = []
    result = tracer(mesh).run(seeds, 2, 4, double_line=True, on_trace=traces.append)
    assert [t.reached_endpoint for t in traces] == [True, True, False, True]
    wall = traces[2]
    assert wall.toroidal_turns == pytest.approx(hit_turn, abs=1e-12)
    assert wall.wall_xyz[0, 2] == pytest.approx(-mesh.a, abs=1e-12)
    assert sum(map(len, wall.crossings)) == int(4 * hit_turn)
    assert result.available_surface_indices == [1] and result.detected_lcfs_index == 1
    np.testing.assert_allclose(result.toroidal_turns, [2 + hit_turn, 4], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(result.forward_counts, np.full((2, 4), 2))
    plane = pack_plane([surface[-1] for surface in result.crossings], mesh.R0)
    assert np.isnan(plane[0, :, 2 + int(hit_turn):]).all()


def test_outward_launch_rounded_outside_wall():
    mesh = helical_mesh(0.005)
    trace = next(tracer(mesh).trace_lines([[mesh.a, np.pi/4, 0.1]], 1, 4))
    assert trace.toroidal_turns == 0 and not trace.reached_endpoint
    assert not any(map(len, trace.crossings))


def test_one_node_pulse_resolves_wall_and_lcfs_at_default_step():
    # Each 72-degree sector contains one triangular pulse of area .02*h.
    pitch = np.zeros(72)
    pitch[35] = .02
    mesh = helical_mesh(pitch, nphi=72)
    solve = Poincare(mesh, workers=1, rtol=2.49e-12, atol=1e-8)
    assert solve.max_step_rad == mesh.dphi
    seeds = [[r, np.pi/2, 0.] for r in (.2498, .2495, .1)]
    traces = []
    result = solve.run(seeds, 1, 7, on_trace=traces.append)
    # Integrate the small triangles on the falling edge of pulse 1
    # and the rising edge of pulse 2, respectively.
    area = .02 * mesh.dphi
    first = .1 + (1 - np.sqrt(2*(area - .0002)/area))/360
    second = .3 - (1 - np.sqrt(2*(.0005 - area)/area))/360
    np.testing.assert_allclose(result.toroidal_turns, [first, second, 1.], rtol=0, atol=1e-6)
    assert [t.reached_endpoint for t in traces] == [False, False, True]
    assert result.available_surface_indices == [2] and result.detected_lcfs_index == 2


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("step_fraction", [1., .5, .125])
@pytest.mark.parametrize("planes", [80, 4])
def test_grazing_first_exit_before_reentry(direction, step_fraction, planes):
    # The peak lies on plane 5 of 80, or entirely before the first of 4.
    # Reverse the sampled pitch and its sign to mirror the same excursion.
    h = TAU/40
    phi = h * np.arange(1, 9)
    pitch = direction * .005 * np.cos(5*(direction*phi - h/2))
    mesh = helical_mesh(pitch, sign=direction)
    solve = Poincare(mesh, workers=1, rtol=2.49e-12,
                     atol=1e-12, max_step_rad=step_fraction*h)
    # Exact integral of linear pitch up to the peak at 2.5 cells, then
    # invert the final quadratic segment for a 1 micron overshoot.
    v0, v2 = .005 * np.cos([2.5*h, 7.5*h])
    peak_height = h*(v0 + (v0 + v2)/2 + v2/4)
    seed = [mesh.a - peak_height + 1e-6, np.pi/2, 0.]
    expected = (2.5*h - np.sqrt(1e-6*h/v2))/TAU
    trace = next(solve.trace_lines([seed], 1, planes))
    assert not trace.reached_endpoint
    assert trace.toroidal_turns == pytest.approx(expected, abs=5e-8)
    assert trace.wall_xyz[0, 2] == pytest.approx(mesh.a, abs=1e-13)
    assert sum(map(len, trace.crossings)) == int(expected*planes)
    assert np.all(np.vstack(trace.crossings)[:, 2] < mesh.a)


def test_two_excursions_in_one_dense_step_and_unresolved_tangency():
    # Analytic quartic dense trajectory with equal peaks at 1/4 and 3/4.
    # Even the midpoint of this step is inside the vessel.
    field = SimpleNamespace(R0=1., a=.25, max_speed=.02)

    def dense(phi):
        return np.array([np.ones_like(phi), .25 + depth - .05*((phi-.25)*(phi-.75))**2])

    times = np.array([0., 1.])
    depth = 1e-7
    step = SimpleNamespace(t=times, y=dense(times), sol=dense, status=0)
    expected = .5 - np.sqrt(.25**2 + np.sqrt(depth/.05))
    event = poincare_solver._first_wall(step, field, 1e-14, previous_steps=0, step_error=1e-12)
    assert event == pytest.approx(expected, abs=1e-11)
    depth = 0.
    step.y = dense(times)
    with pytest.raises(RuntimeError, match="Unresolved grazing"):
        poincare_solver._first_wall(step, field, 1e-14, previous_steps=0, step_error=1e-12)


def test_unresolved_grazing_peak_does_not_count_as_confinement():
    h = TAU/40
    mesh = helical_mesh(.005 * np.cos(5*h*(np.arange(1, 9) - .5)))
    # Same analytically integrated pitch as the first-exit test, with a
    # tangent peak. Its computed gap can exceed FP64 roundoff either way.
    seed = [.2486861609192411, np.pi/2, 0.]
    solve = Poincare(mesh, workers=1, rtol=2.49e-12,
                     atol=1e-12, max_step_rad=h/2)
    with pytest.raises(RuntimeError, match="Unresolved grazing"):
        next(solve.trace_lines([seed], 1, 4))


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("step_fraction", [1., .5, .125])
def test_roundoff_at_terminal_plane_and_block_restart(direction, step_fraction, monkeypatch):
    monkeypatch.setattr(poincare_solver, "_BLOCK_TURNS", 1)
    mesh = helical_mesh(1/(64*TAU), sign=direction, nphi=72)
    solve = Poincare(mesh, workers=1, rtol=2.49e-12,
                     atol=1e-8, max_step_rad=mesh.dphi*step_fraction)
    # The same wall contact is the final endpoint or a block boundary.
    def line(offset, spins):
        seed = [.234375 + offset, direction*np.pi/2, 0.]
        return next(solve.trace_lines([seed], spins, 4))

    for spins in (1, 2):
        trace = line(0., spins)
        assert not trace.reached_endpoint and trace.toroidal_turns == 1.
        assert list(map(len, trace.crossings)) == [1]*4
        np.testing.assert_allclose(trace.crossings[-1], [[1., 0., direction*.25]], atol=1e-12, rtol=0)
    # One tenth of a nanometre is far below ATOL but above accumulated FP64 noise.
    before = line(1e-10, 1)
    assert not before.reached_endpoint and not len(before.crossings[-1])
    assert before.toroidal_turns == pytest.approx(1 - 64e-10, abs=1e-11)
    assert line(-1e-10, 1).reached_endpoint
    after = line(-1e-10, 2)
    assert not after.reached_endpoint and after.toroidal_turns == pytest.approx(1 + 64e-10, abs=1e-11)
    assert list(map(len, after.crossings)) == [1]*4


def test_block_and_step_controls(monkeypatch):
    solve = poincare_solver.solve_ivp
    blocks = []

    def record(rhs, span, state, **options):
        assert options["max_step"] == 0.2
        result = solve(rhs, span, state, **options)
        assert result.t[-1] == span[-1]
        blocks.append((span[-1] - span[0])/TAU)
        return result

    monkeypatch.setattr(poincare_solver, "solve_ivp", record)
    mesh = helical_mesh(0.001)
    mesh.setErrorField([0.0001, 0., 0.])
    next(tracer(mesh, max_step_rad=0.2).trace_lines([[0.1, 0., 0.2]], 9, 5))
    np.testing.assert_allclose(blocks, [8, 1], atol=1e-15, rtol=0)
    blocks.clear()
    traces = []
    for block in (2, 3):
        monkeypatch.setattr(poincare_solver, "_BLOCK_TURNS", block)
        traces.append(next(tracer(mesh, max_step_rad=0.2).trace_lines([[0.1, 0., 0.2]], 3, 5)))
    np.testing.assert_allclose(blocks, [2, 1, 3], atol=1e-15, rtol=0)
    for trace in traces:
        assert list(map(len, trace.crossings)) == [3]*5  # Off-plane restart points are never saved.
    # Restarts change adaptive steps across the interpolated field's cell faces.
    np.testing.assert_allclose(traces[0].crossings, traces[1].crossings, atol=2e-8, rtol=0)


@pytest.mark.parametrize("factor", [0., 1e-12, -1., np.nan, np.inf])
def test_invalid_toroidal_component(factor):
    mesh = helical_mesh()
    mesh.Bx[1, 2, 3] *= factor
    mesh.By[1, 2, 3] *= factor
    with pytest.raises(ValueError, match="B_phi"):
        tracer(mesh)


def test_error_field_can_invalidate_a_later_sector():
    mesh = helical_mesh()
    mesh.setErrorField([-1.1, 0., 0.])
    with pytest.raises(ValueError, match="changes sign"):
        tracer(mesh)


def test_straight_angle_uses_verified_sign_despite_cartesian_cancellation(tmp_path):
    from illiad.flux.straight_angle_output import StraightAngleOutput

    mesh = helical_mesh(sign=-1)
    phi = mesh.dphi/2
    # The exact clockwise projection stays negative. Cartesian basis rotation
    # attenuates the coil by cos(phi) at this midpoint, reversing its total sign.
    ephi = np.array([-np.sin(phi), -np.cos(phi), 0.])
    mesh.setErrorField(.999 * ephi)
    assert mesh.evaluate([1.1, 0., phi], "cylindrical") @ ephi > 0
    direction = tracer(mesh).field.sign
    assert direction == -1
    settings = dict(SL_MODES=2, SL_MAX_REL_ERROR=.03, SL_REGULARIZATION=1e-8, SL_NTHETA=12)
    sampling = dict(START_RADIUS=.1, END_RADIUS=.02, NLINES=2, IC_PHI_DEG=4.5, IC_THETA_DEG=0.)
    output = StraightAngleOutput(SimpleNamespace(data=tmp_path), SimpleNamespace(field=mesh),
                                 settings, sampling, 80, toroidal_direction=direction)
    assert output.direction == -1
    np.testing.assert_array_equal(output.launch_grid, [1, 1])


@pytest.mark.parametrize("error", [(0, 0, 0), (0, 0, 0.02), (0.03, -0.04, 0.02)])
def test_period_images_and_lab_error_at_nodes(error):
    mesh = helical_mesh(0.004)
    mesh.setErrorField(error)
    field = AngleField(mesh)
    assert field.nphi == mesh.nphi * (5 if any(error[:2]) else 1)
    # Compare to Cartesian projection only at nodes, where interpolation commutes.
    for phi in mesh.dphi * np.arange(-2, 43):
        radius = 1.125
        bx, by, bz = mesh.evaluate([radius, 0., phi], "cylindrical")
        br = bx * np.cos(phi) - by * np.sin(phi)
        bp = -bx * np.sin(phi) - by * np.cos(phi)
        np.testing.assert_allclose(field.rhs(phi, (radius, 0.)), radius * np.array([br, bz]) / bp,
                                   atol=2e-15, rtol=0)


@pytest.mark.parametrize("sign", [1, -1])
def test_between_node_lab_cancellation(sign):
    mesh = helical_mesh(sign=sign)
    phase = mesh.dphi/2
    # All signed nodal denominators exceed .001 T, but the midpoint is -.002 T.
    mesh.Bx *= .998
    mesh.By *= .998
    mesh.setErrorField(sign * np.array([np.sin(phase), np.cos(phase), 0.]))
    with pytest.raises(ValueError, match="B_phi.*between"):
        AngleField(mesh)


@pytest.mark.parametrize("minimum", [-1e-4, 1e-12, 1e-4])
def test_sloping_coil_in_later_sector(minimum):
    mesh = helical_mesh(sign=-1)
    # In the first cell of sector 3 the signed total is c + slope*t
    # minus cos(t - phase). Place its minimum at t = dphi/4.
    t, slope = mesh.dphi/4, .04
    c = minimum + np.sqrt(1 - slope**2) - slope*t
    coil = np.full(mesh.nphi, 1.1)
    coil[-1], coil[0] = c, c + slope*mesh.dphi
    mesh.Bx *= coil
    mesh.By *= coil
    phase = 2*mesh.phi_max + t + np.arcsin(slope)
    mesh.setErrorField([-np.sin(phase), -np.cos(phase), 0.])
    if minimum > 1e-8:
        assert AngleField(mesh).sign == -1
    else:
        with pytest.raises(ValueError, match="B_phi.*between"):
            AngleField(mesh)


def test_constant_pitch_and_convex_corner_weights():
    field = AngleField(helical_mesh(.004))
    r, t, p = 2.31*field.dr, 3.72*field.dtheta, 5.19*field.dphi
    rz = (1 + r*np.cos(t), r*np.sin(t))
    np.testing.assert_allclose(field.rhs(p, rz), (0., .004), atol=1e-15, rtol=0)
    # Recover each weight by giving just its node unit vertical pitch.
    weights = []
    for i, j, k in np.ndindex(2, 2, 2):
        pitch = np.zeros_like(field.fz)
        pitch[2+i, 2+j, 4+k] = 1.
        weights.append(AngleField(helical_mesh(pitch)).rhs(p, rz)[1])
    assert min(weights) > 0
    assert sum(weights) == pytest.approx(1., abs=1e-15)


def test_trilinear_pitch_from_origin_to_wall():
    # Multilinear in local geometric coordinates, single-valued at rho=0.
    def pitch(r, t, p):
        return .004 + r*(.2 + .03*t - .07*p + .01*t*p)

    rho = np.linspace(0, .25, 9)[:, None, None]
    theta = TAU * np.arange(1, 13)[None, :, None] / 12
    phi = TAU * np.arange(1, 9) / 40
    field = AngleField(helical_mesh(pitch(rho, theta, phi)))
    assert field.fr.dtype == field.fz.dtype == np.float64
    for r in (0., field.dr/2, .117, field.a, field.a + .017):
        for t, p in ((.69, .28), (4.27, .89)):
            rz = (1 + r*np.cos(t), r*np.sin(t))
            expected = (0., pitch(min(r, field.a), t, p))
            np.testing.assert_allclose(field.rhs(p, rz), expected, atol=2e-15, rtol=0)


@pytest.mark.parametrize("lab", [False, True])
def test_continuity_and_speed_bound(lab):
    mesh = helical_mesh(.004)
    if lab:
        mesh.setErrorField([.03, -.04, .02])
    rng = np.random.default_rng(7)
    mesh.Bz[1:] = rng.normal(size=mesh.Bz[1:].shape)
    field = AngleField(mesh)
    bound = np.hypot(field.fr, field.fz).max()
    assert field.max_speed == bound
    # Approach an internal radial face off the angular nodes, and cross
    # both angular seams including the physical sector boundary.
    for point, axis in [((.125, .69, .23), 0), ((.114, 0., .23), 1),
                        ((.114, .69, mesh.phi_max), 2), ((.114, .69, TAU), 2)]:
        sides = []
        for delta in (-1e-12, 1e-12):
            r, t, p = point + delta*np.eye(3)[axis]
            sides.append(field.rhs(p, (1 + r*np.cos(t), r*np.sin(t))))
        np.testing.assert_allclose(*sides, atol=5e-10, rtol=0)
    for r, t, p in rng.uniform([0., 0., -TAU], [.27, TAU, TAU], (100, 3)):
        assert np.hypot(*field.rhs(p, (1 + r*np.cos(t), r*np.sin(t)))) <= bound*(1 + 1e-15)
    assert field.rhs(0., (1.25, 0.)) == field.rhs(0., (1.251, 0.))


def test_circular_orbit_converges_with_poloidal_resolution():
    # x' = -iota Z and Z' = iota x, so x+iZ rotates at constant iota.
    iota, r, t = .23, .107, .31
    errors = []
    for nt in (16, 32, 64):
        rho = np.linspace(0., .25, 9)[:, None, None]
        theta = TAU * np.arange(1, nt+1)[None, :, None] / nt
        phi = TAU * np.arange(1, 9) / 40
        x, z = rho*np.cos(theta), rho*np.sin(theta)
        h = 1 + 30*(x*x + z*z)
        br = -iota*h*z/(1 + x)
        basis = np.empty((3, 9, nt, 8))
        basis[0] = br*np.cos(phi) - h*np.sin(phi)
        basis[1] = -br*np.sin(phi) - h*np.cos(phi)
        basis[2] = iota*h*x/(1 + x)
        mesh = Mesh(R0=1., a=.25)
        mesh.loadCartesianField(basis, period=(0, 1, 5), att_mult=1.)
        trace = next(tracer(mesh, solver="DOP853").trace_lines([[r, t, 0.]], 1, 17))
        assert trace.reached_endpoint
        xyz = np.vstack(trace.crossings)
        orbit = np.hypot(*xyz[:, :2].T) - 1 + 1j*xyz[:, 2]
        exact = r*np.exp(1j*(t + iota*TAU*np.arange(1, 18)/17))
        errors.append(np.max(np.abs(orbit - exact)))
    # The nodal RHS is linear along each ray. Angular chord error is
    # second order, below 0.14 mm after one turn with 64 poloidal nodes.
    assert errors[-1] < 1.4e-4
    np.testing.assert_allclose(np.divide(errors[:-1], errors[1:]), 4., rtol=.1)


@pytest.mark.parametrize("double_line", [False, True])
def test_spawn_and_parent_callback_match_serial_with_lab_error(double_line):
    mesh = helical_mesh(0.002, -1)
    mesh.setErrorField([0.001, 0.0004, 0.0002])
    seeds = [[0.1, 0., 0.2], [0.02, 0., 0.2]]
    serial = tracer(mesh).run(seeds, 1, 7, double_line=double_line)
    consumed = []
    parallel = tracer(mesh, workers=2).run(seeds, 1, 7, double_line=double_line, on_trace=consumed.append)
    assert len(consumed) == (4 if double_line else 2)
    for i, trace in enumerate(consumed):
        direction_index, surface = divmod(i, len(seeds))
        assert trace.reached_endpoint
        for hits, combined in zip(trace.crossings, serial.crossings[surface], strict=True):
            np.testing.assert_array_equal(hits, combined[[direction_index]], strict=True)
    assert serial.available_surface_indices == parallel.available_surface_indices == [0, 1]
    assert serial.detected_lcfs_index == parallel.detected_lcfs_index == 1
    np.testing.assert_array_equal(serial.toroidal_turns, parallel.toroidal_turns, strict=True)
    if double_line:
        np.testing.assert_array_equal(serial.forward_counts, parallel.forward_counts, strict=True)
    else:
        assert serial.forward_counts is parallel.forward_counts is None
    for left, right in zip(serial.crossings, parallel.crossings, strict=True):
        np.testing.assert_array_equal(left, right, strict=True)
