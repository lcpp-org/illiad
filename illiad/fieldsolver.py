"""Generate magnetic-field arrays from coil geometry."""

from pathlib import Path

import numpy as np
import warp as wp

from .utilities.coordtrans import rot_vecXYZ_byPHI

# The tracked coil file differs by up to about 1 micrometre after rounding.
_CLOSURE_TOLERANCE_M = 2e-6


def _parse_coils(coil_text):
    """Return (label, signed turns, float64 vertices in metres) in file order."""
    records = [(n, line.split()) for n, line in enumerate(coil_text.splitlines(), 1) if line.strip()]
    if (len(records) < 4 or len(records[0][1]) != 2 or records[0][1][0] != "periods"
            or records[1][1] != ["begin", "filament"] or records[2][1] != ["mirror", "NIL"]
            or records[-1][1] != ["end"]):
        raise ValueError("Expected 'periods N', 'begin filament', 'mirror NIL', and a final 'end'")
    try:
        periods = int(records[0][1][1])
    except ValueError as exc:
        raise ValueError("The periods header requires a positive integer") from exc
    if periods < 1:
        raise ValueError("The periods header requires a positive integer")

    filaments = []
    vertices = []
    groups = {}
    for line, fields in records[3:-1]:
        if len(fields) not in (4, 6):
            raise ValueError(f"Line {line}: expected x y z turns with a group and label on closing records")
        try:
            x, y, z, turns = map(float, fields[:4])
            group = int(fields[4]) if len(fields) == 6 else None
        except ValueError as exc:
            raise ValueError(f"Line {line}: invalid coordinate, turn weight, or group number") from exc
        if not np.isfinite((x, y, z, turns)).all():
            raise ValueError(f"Line {line}: coordinates and turn weight must be finite")
        if group is None:
            if not vertices:
                signed_turns = turns
            if turns == 0 or turns != signed_turns:
                raise ValueError(f"Line {line}: filament turn weight must be consistent and nonzero")
            vertices.append((x, y, z))
            continue

        label = fields[5]
        if turns != 0 or len(set(vertices)) < 3:
            raise ValueError(f"Line {line}: a tagged zero-turn closing marker requires at least three distinct vertices")
        if np.linalg.norm(np.subtract((x, y, z), vertices[0])) > _CLOSURE_TOLERANCE_M:
            raise ValueError(f"Line {line}: closing marker must be within {_CLOSURE_TOLERANCE_M:g} m of the first vertex")
        if groups.setdefault(group, label) != label:
            raise ValueError(f"Line {line}: inconsistent coil label for group {group}")
        xyz = np.asarray(vertices, dtype=np.float64)
        if np.any(np.all(xyz == np.roll(xyz, 1, axis=0), axis=1)):
            raise ValueError(f"Line {line}: filament contains a zero-length segment")
        filaments.append((label, signed_turns, xyz))
        vertices = []

    if vertices or not filaments:
        raise ValueError("Expected complete filaments terminated by tagged closing records")
    return filaments


def _offset_vertices(xyz, offset_deg):
    """Apply an effective clockwise toroidal offset without changing the input."""
    if offset_deg == 0.0:
        return xyz
    return rot_vecXYZ_byPHI(xyz, np.deg2rad(offset_deg))


@wp.kernel(enable_backward=False)
def _biot_savart_points(
    nodes: wp.array(dtype=wp.vec3d),
    midpoints: wp.array(dtype=wp.vec3d),
    current_lengths: wp.array(dtype=wp.vec3d),
    field: wp.array(dtype=wp.vec3d),
):
    i = wp.tid()
    node = nodes[i]
    total = wp.vec3d(wp.float64(0.0))
    for j in range(midpoints.shape[0]):
        displacement = node - midpoints[j]
        distance = wp.length(displacement)
        # A coincident midpoint remains singular and fails basis validation.
        total += wp.cross(current_lengths[j], displacement) / (distance * distance * distance)
    field[i] = wp.float64(1e-7) * total


def _segment_data(filaments, currents):
    midpoints = []
    current_lengths = []
    for label, turns, vertices in filaments:
        previous = np.roll(vertices, 1, axis=0)
        midpoints.append((previous + vertices) / 2)
        current_lengths.append((turns * currents[label]) * (vertices - previous))
    return np.concatenate(midpoints), np.concatenate(current_lengths)


def biotsavart_mesh(mesh, filament, current, Npoints):
    """Return a single closed filament's field on a Cartesian NumPy mesh.

    The mesh has axes (component, r, theta, phi). The filament has shape
    (3, Npoints) in metres, and current is in amperes.
    """
    vertices = np.asarray(filament, dtype=np.float64).T[:Npoints]
    return _field_on_mesh(mesh, [(None, 1, vertices)], {None: current})


def field_from_coils(coil_file, mesh_size, mesh_periodicity, major_radius, minor_radius, currents):
    """Return a summed Cartesian field in tesla with axes (component, r, theta, phi).

    Supply currents in amperes keyed by the coil file's type names (Helix,
    toroidal_field and Vertical_Field_Coil). Radii and coil positions are in metres.
    """
    filaments = _parse_coils(Path(coil_file).read_text(encoding="utf-8"))
    mesh = _coil_mesh(mesh_size, mesh_periodicity, major_radius, minor_radius)
    return _field_on_mesh(mesh, filaments, currents)


def _coil_mesh(mesh_size, mesh_periodicity, major_radius, minor_radius):
    ## DEFINE MESH PERIODICITY
    ## 0: NOT PERIODIC
    ## 1: 2PI PERIODIC
    ## >1: HIGHER PERIODICITY (i.e (2PI)/N  PERIODIC)

    nr     = int( mesh_size[0] / max(1, mesh_periodicity[0]) )
    ntheta = int( mesh_size[1] / max(1, mesh_periodicity[1]) )
    nphi   = int( mesh_size[2] / max(1, mesh_periodicity[2]) )

    r_prd, theta_prd, phi_prd = mesh_periodicity

    ## IF THE DIMENSION IS NOT PERIODIC, START AT 0
    ## IF IT IS PERIODIC, START AT DX (WHERE X IS THE COORDINATE)
    if r_prd:
        r_maximum = minor_radius*r_prd
        dr = r_maximum/nr
        r_minimum = dr
    else:
        r_maximum = minor_radius
        dr = r_maximum/(nr-1)
        r_minimum = 0.

    if theta_prd:
        theta_maximum = (2*np.pi) / theta_prd
        dtheta = theta_maximum/ntheta
        theta_minimum = dtheta
    else:
        theta_maximum = (2*np.pi)
        dtheta = theta_maximum/(ntheta-1)
        theta_minimum = 0.

    if phi_prd:
        phi_maximum = (2*np.pi) / phi_prd
        dphi = phi_maximum/nphi
        phi_minimum = dphi
    else:
        phi_maximum = (2*np.pi)
        dphi = phi_maximum/(nphi-1)
        phi_minimum = 0.

    print(' nr={}, ntheta={}, nphi={}'.format(nr, ntheta, nphi))
    print(' max. r={}, max. theta={}, max. phi={}'.format(r_maximum, theta_maximum, phi_maximum))
    print(' min. r={}, min. theta={}, min. phi={}'.format(r_minimum, theta_minimum, phi_minimum))
    ## END MESH PERIODICITY SETUP

    # Keep the release's float32 node arithmetic before promoting to float64.
    r = np.linspace(r_minimum, r_maximum, nr, dtype=np.float32)[:, None, None]
    theta = np.linspace(theta_minimum, theta_maximum, ntheta, dtype=np.float32)[None, :, None]
    phi = np.linspace(phi_minimum, phi_maximum, nphi, dtype=np.float32)[None, None, :]

    radius = np.float32(major_radius) + r * np.cos(theta)
    x = radius * np.cos(phi)
    y = -radius * np.sin(phi)
    z = np.broadcast_to(r * np.sin(theta), x.shape)
    return np.stack((x, y, z))


def _field_on_mesh(xyz_mesh, filaments, currents):
    device = wp.get_device()
    midpoints, current_lengths = _segment_data(filaments, currents)
    nodes = wp.array(np.ascontiguousarray(xyz_mesh.reshape(3, -1).T, dtype=np.float64),
                     dtype=wp.vec3d, device=device)
    midpoints = wp.array(midpoints, dtype=wp.vec3d, device=device)
    current_lengths = wp.array(current_lengths, dtype=wp.vec3d, device=device)
    field = wp.empty_like(nodes)
    wp.launch(_biot_savart_points, dim=len(nodes), inputs=[nodes, midpoints, current_lengths],
              outputs=[field], device=device)
    return np.ascontiguousarray(field.numpy().T.reshape(xyz_mesh.shape))
