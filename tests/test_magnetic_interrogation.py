"""Public NumPy field interrogation and trilinear mesh interpolation."""

import numpy as np
import pytest
import warp as wp

from illiad.mesh import Mesh
from illiad.mesh.warp_mesh import ScalarGrid, make_density_grid, sample_scalar, sample_vectors, upload_magnetic_grid
from illiad.utilities.coordtrans import RTP_to_XYZ_many


@wp.kernel(enable_backward=False)
def _sample_scalars(grid: ScalarGrid, xyz: wp.array(dtype=wp.vec3d), values: wp.array(dtype=wp.float64)):
    i = wp.tid()
    values[i] = sample_scalar(grid, xyz[i])


def warp_scalars(field, xyz):
    grid = make_density_grid(field.value.T, R0=field.R0, a=field.a, device="cpu")
    points = wp.array(xyz, dtype=wp.vec3d, device="cpu")
    out = wp.empty(len(xyz), dtype=wp.float64, device="cpu")
    wp.launch(_sample_scalars, len(xyz), inputs=[grid, points, out], device="cpu")
    return out.numpy()


@pytest.mark.parametrize("a,nr", [(0.25, 3), (0.25, 5), (0.19, 191)])
def test_radial_interpolation_reaches_both_endpoints(a, nr):
    field = Mesh(1., a)
    values = np.zeros((3, nr, 4, 4))
    values[0] = np.arange(nr)[:, None, None]
    field.loadCartesianField(values, [0, 1, 1], att_mult=1.)
    radii = np.r_[np.linspace(0., a, nr), np.nextafter(a, 0.), a * np.array([0.09, 0.23, 0.62, 0.97])]
    rtp = np.column_stack((radii, np.zeros((len(radii), 2))))
    low_level = np.stack([field.interpField(point, Cart=False)[0] for point in rtp])
    grid = upload_magnetic_grid(field, device="cpu")
    sampled = sample_vectors(grid, RTP_to_XYZ_many(rtp, field.R0), clamp_exterior=True)
    np.testing.assert_allclose(low_level, sampled, rtol=0, atol=1e-12)
    np.testing.assert_allclose(low_level[:, 0], radii / field.dr, rtol=0, atol=1e-12)
    assert low_level[nr, 0] == pytest.approx(nr - 1, rel=0, abs=1e-12)
    np.testing.assert_allclose(field.evaluate(rtp, "toroidal"), low_level, rtol=0, atol=1e-12)


@pytest.mark.parametrize("a,nr", [(0.25, 5), (0.19, 6), (0.19, 191)])
def test_scalar_radial_nodes_and_wall_roundoff(tmp_path, a, nr):
    field = Mesh(0.72, a)
    radial = np.r_[np.linspace(1., 4., nr - 2), 7., 31.]
    path = tmp_path / "scalar.npy"
    np.save(path, np.broadcast_to(radial, (10, 8, nr)))
    field.loadScalarField(path, [0, 1, 1])

    def sample(rho):
        return field.interpScalarField([rho, np.pi / 2, 0.], Cart=False)[0].item()

    np.testing.assert_allclose([sample(r) for r in np.linspace(0., a, nr)], radial, rtol=0, atol=1e-12)
    assert sample(np.nextafter(a, 0.)) == pytest.approx(31., abs=1e-12)
    assert sample(a - 1e-6 * field.dr) == pytest.approx(31. - 24e-6, abs=1e-12)
    # Explicit exterior trial radii retain their remainder in the last cell.
    assert sample(np.nextafter(a, np.inf)) == pytest.approx(7., abs=1e-12)
    assert sample(a + field.dr / 4) == pytest.approx(13., abs=1e-12)

    outside_xyz = [np.nextafter(field.R0 + a, np.inf), 0., 0.]
    assert field.interpScalarField(outside_xyz)[0].item() == pytest.approx(31., abs=1e-12)
    xyz = [[field.R0, 0., a - field.dr], [field.R0, 0., a], outside_xyz, [field.R0, 0., a + field.dr / 4]]
    np.testing.assert_allclose(warp_scalars(field, xyz), [7., 31., 31., 13.], rtol=0, atol=1e-12)


def test_wall_fix_preserves_internal_exterior_evaluations():
    field = Mesh(1., 0.25)
    values = np.zeros((3, 3, 4, 4))
    values[0] = np.arange(3)[:, None, None]
    field.loadCartesianField(values, [0, 1, 1], att_mult=1.)
    exterior = [np.nextafter(field.a, np.inf), 0., 0.]
    assert field.interpField(exterior, Cart=False)[0][0] == pytest.approx(1., rel=0, abs=1e-14)


@pytest.fixture
def nodal_field():
    field = Mesh(1., 0.25)
    r, theta, phi = np.ix_(np.arange(5), np.arange(1, 9) * np.pi / 4, np.arange(1, 9) * np.pi / 20)
    horizontal = 2 + r * (0.2 + np.cos(theta))
    # Each toroidal sector is a rotation of the stored sector. Axis nodes
    # coincide in space and therefore have the same field at any theta.
    nodes = np.stack((horizontal * np.cos(phi), -horizontal * np.sin(phi),
                      np.broadcast_to(3 + r * np.sin(theta), (5, 8, 8))))
    field.loadCartesianField(nodes, [0, 1, 5], att_mult=1.)
    return field, nodes


def test_public_interrogation_recovers_stored_cartesian_nodes(nodal_field):
    field, nodes = nodal_field
    rtp = np.array(np.meshgrid(np.arange(5) * field.dr, np.arange(1, 9) * field.dtheta,
                               np.arange(1, 9) * field.dphi, indexing="ij")).reshape(3, -1).T
    expected = nodes.reshape(3, -1).T
    np.testing.assert_allclose(field.evaluate(rtp, "toroidal"), expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(field.evaluate(RTP_to_XYZ_many(rtp, field.R0)), expected, rtol=0, atol=3e-14)


def test_trilinear_fields_in_first_and_interior_cells(tmp_path):
    # Angular ramps are local to the sampled cells, away from both seams.
    def analytic(r, theta, phi):
        return np.stack((2 + r * theta * phi, phi - r * theta, r * (1 + phi)), axis=-1)

    field = Mesh(1., 0.25)
    axes = np.linspace(0., field.a, 5), np.arange(1, 9) * np.pi / 4, np.arange(1, 11) * np.pi / 5
    nodes = analytic(*np.meshgrid(*axes, indexing="ij"))
    field.loadCartesianField(np.moveaxis(nodes, -1, 0), [0, 1, 1], att_mult=1.)
    rtp = np.array([[0.5 * field.dr, 1.27, 1.61], [0.09, 2.73, 3.41], [0.19, 4.13, 0.98]])
    expected = analytic(*rtp.T)
    np.testing.assert_allclose(field.evaluate(rtp, "toroidal"), expected, rtol=0, atol=1e-14)
    grid = upload_magnetic_grid(field, device="cpu")
    xyz = RTP_to_XYZ_many(rtp, field.R0)
    np.testing.assert_allclose(sample_vectors(grid, xyz), expected, rtol=0, atol=1e-14)

    path = tmp_path / "scalar.npy"
    for values, reference in [(nodes[..., 0], expected[:, 0]), (np.full(nodes.shape[:3], 2.75), 2.75)]:
        np.save(path, values.T)
        field.loadScalarField(path, [0, 1, 1])
        actual = [field.interpScalarField(pt, Cart=False)[0].item() for pt in rtp]
        np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-14)
        sampled = warp_scalars(field, xyz)
        np.testing.assert_allclose(sampled, reference, rtol=0, atol=1e-14)


def test_equivalent_coordinate_modes_and_periodic_boundaries(nodal_field):
    field, _ = nodal_field
    seam = field.phi_max
    rtp = np.array([
        [0.05, 0., 0.], [0.11, np.pi, 0.3], [0.2, np.pi / 2, -0.9], [0.18, -np.pi / 2, 4.2],
        [0., 0.9, 2.8], [field.a, 0.2, 3.1], [0.08, 9.2, 14.], [field.a, 1.9, 2 * np.pi],
        *[[0.17, 2.1, seam + delta] for delta in (-1e-9, 0., 1e-9)],
        *[[0.19, 2.1, delta] for delta in (-1e-9, 0., 1e-9)],
        *[[0.17, delta, 4.1] for delta in (-1e-9, 0., 1e-9)],
        [0.12, 1e20, -1e20], [0.05, -1e-17, -1e-17],
    ])
    xyz = RTP_to_XYZ_many(rtp, field.R0)
    cyl = np.column_stack((field.R0 + rtp[:, 0] * np.cos(rtp[:, 1]), xyz[:, 2], rtp[:, 2]))
    expected = field.evaluate(rtp.tolist(), coordinates="toroidal")
    grid = upload_magnetic_grid(field, device="cpu")
    np.testing.assert_allclose(sample_vectors(grid, xyz, clamp_exterior=True), expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(field.interpField(rtp[-1], Cart=False)[0], expected[0], rtol=0, atol=1e-14)
    assert expected.shape == rtp.shape
    assert expected.dtype == np.float64
    for coordinates, points in (("xyz", xyz), ("cylindrical", cyl), ("toroidal", rtp)):
        actual = field.evaluate(points, coordinates)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
        for point, value in zip(points, expected):
            single = field.evaluate(point.tolist(), coordinates)
            assert single.shape == (3,)
            np.testing.assert_allclose(single, value, rtol=0, atol=1e-14)
        empty = field.evaluate(np.empty((0, 3)), coordinates)
        assert empty.shape == (0, 3)
        assert empty.dtype == np.float64
    np.testing.assert_allclose(expected[[8, 10]], np.broadcast_to(expected[9], (2, 3)), rtol=0, atol=1e-8)
    np.testing.assert_allclose(expected[[11, 13]], np.broadcast_to(expected[12], (2, 3)), rtol=0, atol=1e-8)
    np.testing.assert_allclose(expected[[14, 16]], np.broadcast_to(expected[15], (2, 3)), rtol=0, atol=1e-8)


def test_public_roundoff_at_an_interior_radial_plane(nodal_field):
    field, _ = nodal_field
    rho, theta, phi = 2 * field.dr, 0.7, 0.2
    rtp = [rho, theta, phi]
    xyz = RTP_to_XYZ_many(rtp, field.R0)
    cyl = [field.R0 + rho * np.cos(theta), xyz[2], phi]
    expected, _ = field.interpField(rtp, Cart=False)
    np.testing.assert_allclose(field.evaluate(xyz), expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(field.evaluate(cyl, "cylindrical"), expected, rtol=0, atol=1e-14)
    for radius in (np.nextafter(rho, 0.), np.nextafter(rho, np.inf)):
        # Bypass public plane snapping to check both one-sided face limits.
        raw, _ = field.interpField([radius, theta, phi], Cart=False)
        np.testing.assert_allclose(raw, expected, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(field.evaluate([radius, theta, phi], "toroidal"), expected)


@pytest.mark.parametrize("points,coordinates,message", [
    ([1., 0., 0.], "rtp", "Unsupported coordinates"),
    (None, "xyz", "shape"),
    ([], "xyz", "shape"),
    ([[1., 0., 0.], [0., 1.]], "xyz", "shape"),
    (np.zeros((1, 2, 3)), "xyz", "shape"),
    ([1., 2.], "xyz", "shape"),
    ([1., 0., "up"], "xyz", "real numeric"),
    (np.array([1. + 1j, 0., 0.]), "xyz", "real numeric"),
    ([1., 0., np.nan], "xyz", "finite"),
    ([1., 0., np.inf], "cylindrical", "finite"),
    ([float("inf"), 0., 0.], "toroidal", "finite"),
    ([-0.01, 0., 0.], "cylindrical", "Cylindrical radius"),
    ([-0.01, 0., 0.], "toroidal", "Toroidal minor radius"),
    ([[1., 0., 0.], [1.250000001, 0., 0.]], "xyz", "outside"),
    ([1., 0.250000001, 0.], "cylindrical", "outside"),
    ([0.250000001, 0., 0.], "toroidal", "outside"),
])
def test_invalid_public_queries_raise_value_error(nodal_field, points, coordinates, message):
    field, _ = nodal_field
    with pytest.raises(ValueError, match=message):
        field.evaluate(points, coordinates)


def test_uninitialized_public_field():
    with pytest.raises(ValueError, match="uninitialized"):
        Mesh().evaluate([0.72, 0., 0.])


def test_public_wall_accepts_roundoff_in_all_modes(nodal_field):
    field, _ = nodal_field
    expected = field.evaluate([field.a, 0., 0.], "toroidal")
    outside_xyz = [np.nextafter(field.R0 + field.a, np.inf), 0., 0.]
    np.testing.assert_array_equal(field.interpField(outside_xyz)[0], expected)
    np.testing.assert_array_equal(field.evaluate(outside_xyz, "xyz"), expected)
    np.testing.assert_array_equal(field.evaluate(outside_xyz, "cylindrical"), expected)
    np.testing.assert_array_equal(field.evaluate([np.nextafter(field.a, np.inf), 0., 0.], "toroidal"), expected)
