"""Geometrical toroidal coordinate conventions and near-axis precision."""

import math

import numpy as np
import torch

from illiad.utilities import coordtrans
from illiad.utilities.coordtrans import RTP_to_XYZ_many, XYZ_to_RTP, XYZ_to_RTP_many


def test_xyz_to_rtp_preserves_the_geometrical_axis_and_small_displacements():
    major = 0.72
    phi = np.deg2rad([0., 90., 180., 270., 23., 115., 314.])
    exact_axis = np.array([[major, 0., -0.], [0., -major, 0.], [-major, 0., 0.], [0., major, 0.]])
    rtp = np.array(np.meshgrid(
        [1e-14, 1e-12, 1e-10, 1e-8, 1e-6],
        [0., np.pi / 2, np.pi, 3 * np.pi / 2, 0.7, 4.],
        phi, indexing="ij",
    )).reshape(3, -1).T
    xyz = np.concatenate((exact_axis, RTP_to_XYZ_many(rtp, major)))
    single = np.stack([XYZ_to_RTP(point, major) for point in xyz])
    batch = XYZ_to_RTP_many(xyz, major)
    expected = [math.hypot(math.hypot(x, y) - major, z) for x, y, z in xyz]
    np.testing.assert_array_equal(single, batch)
    # The independent hypot can round the intermediate major radius differently.
    np.testing.assert_allclose(batch[:, 0], expected, rtol=2e-16, atol=np.spacing(major))
    np.testing.assert_allclose(batch[4:, 0], rtp[:, 0], rtol=0, atol=2 * np.spacing(major))
    np.testing.assert_array_equal(batch[:4, 0:2], 0.)
    np.testing.assert_allclose(batch[:4, 2], phi[:4], rtol=0, atol=1e-15)
    assert np.all(batch[4:, 0] > 0.)


def test_xyz_to_rtp_round_trips_interior_positions_and_wraps_angles():
    rtp = np.array([[[0.017, -0.8, -0.5], [0.02, 0., np.pi]],
                    [[0.056, np.pi, 0.], [0.166, 8.3, 11.]]])
    xyz = RTP_to_XYZ_many(rtp)
    batch = XYZ_to_RTP_many(xyz)
    single = np.stack([XYZ_to_RTP(point) for point in xyz.reshape(-1, 3)]).reshape(rtp.shape)
    np.testing.assert_array_equal(single, batch)
    expected = rtp.copy()
    expected[..., 1:] %= 2 * np.pi
    np.testing.assert_allclose(batch, expected, rtol=0, atol=4e-15)
    np.testing.assert_allclose(RTP_to_XYZ_many(batch), xyz, rtol=0, atol=4e-16)


def test_torch_transform_respects_an_explicit_device(monkeypatch):
    # A meta tensor makes the override observable even in the CPU-only suite.
    monkeypatch.setattr(coordtrans, "device", torch.device("meta"))
    converted = coordtrans.XYZ_to_RTP2([[0.8, 0.02, 0.01]])
    assert converted.device.type == "meta"
