"""Generate magnetic-field arrays from coil geometry."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .utilities.coordtrans import rot_vecXYZ_byPHI

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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


def biotsavart_mesh(mesh, filament, current, Npoints):
    """Calculates the magnetic field on a mesh of Cartesian points using the Biot-Savart Law for a single current filament.
    Args:
        mesh (torch.Tensor): A tensor of shape (3, nr, ntheta, nphi) representing the Cartesian coordinates of the mesh points where the magnetic field is to be calculated.
        filament (torch.Tensor): A tensor of shape (3, Npoints) representing the 3D coordinates of the filament points defining the current path.
        current (float or torch.Tensor): The current (in Amperes) flowing through the filament.
        Npoints (int): The number of points along the filament (must match filament's second dimension).
    Returns:
        torch.Tensor: A tensor of the same shape as `mesh`, representing the magnetic field vectors (in Tesla) at each mesh point.
    Notes:
        - The calculation uses the Biot-Savart Law and returns the field in SI units (Tesla).
        - The result is scaled by 1.0e-7 (i.e., μ₀/(4π)).
        - Assumes all tensors are on the same device and have compatible shapes.
    """

    B = torch.zeros(mesh.shape, dtype=torch.float64, device=device)

    for i in range(Npoints):
        P1 = filament[:,i-1] # [meters]
        P2 = filament[:,i] # [meters]

        dl = P2 - P1
        dI = current * dl # [Amps*meters]

        midpoint = (P1 + P2) / 2
        Rv = (mesh.T - midpoint)

        Rm = torch.norm(Rv, dim=3).T
        Rm3 = Rm*Rm*Rm

        B += torch.linalg.cross( dI.expand_as(Rv), Rv, dim=3 ).T / Rm3[:None]

    return 1.0e-7 * B # [Tesla]

def loop_through_coils(Bxyz, xyz_mesh, mycoils, coiltype, turns, currents):
    """
    Computes and sums the magnetic field contributions from multiple coils over a mesh grid.
    For each coil in `mycoils`, determines the current based on its type and number of turns,
    computes the magnetic field using the Biot-Savart law, and accumulates the result in `Bxyz`.
    Args:
        Bxyz (np.ndarray or torch.Tensor): The array or tensor to accumulate the total magnetic field (shape: [..., 3]).
        xyz_mesh (np.ndarray or torch.Tensor): The mesh grid of Cartesian coordinates where the field is evaluated.
        mycoils (list): List of coil definitions, each as an array-like of points describing the coil geometry.
        coiltype (list of str): List of coil type strings (e.g., 'Helix', 'toroidal_field', 'Vertical_Field_Coil').
        turns (list or np.ndarray): Number of turns for each coil.
        currents (dict): Current per turn in amperes, keyed by coil type.
    """
    ## CALLS FIELDSOLVER FOR EVERY CURRENT LOOP, SUMS RESULTS
    tic  = perf_counter()
    for n, coil in enumerate(mycoils):

        print(f"Coil({n+1:02d}/{len(mycoils):02d}) {coiltype[n]}", flush=True)
        current = turns[n] * currents[coiltype[n]]

        coilpts = np.asarray(coil, dtype=np.float64)
        thiscoil = torch.tensor(coilpts) #, dtype=torch.float64)
        filament = thiscoil.T[:3].to(device)
        ## Mesh-ified
        N = filament.shape[1]
        Bxyz += biotsavart_mesh(xyz_mesh, filament, current, N)


    toc = perf_counter()
    print('Solution took {:.5f}s'.format(toc-tic))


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

    ## CREATE REGULARLY-=SPACED ARRAYS FOR EACH COORDINATE
    i_R     = torch.linspace(     r_minimum,     r_maximum,     nr)#.astype(np.float64)
    i_THETA = torch.linspace( theta_minimum, theta_maximum, ntheta)#.astype(np.float64)
    i_PHI   = torch.linspace(   phi_minimum,   phi_maximum,   nphi)#.astype(np.float64)

    # Create Cartesian Mesh
    rr, tt, pp = torch.meshgrid(i_R, i_THETA, i_PHI, indexing="ij")
    xx = (major_radius + rr*torch.cos(tt))*torch.cos(pp)
    yy = -(major_radius + rr*torch.cos(tt))*torch.sin(pp)
    zz = rr*torch.sin(tt)
    return torch.stack([xx, yy, zz]).to(device)


def _field_on_mesh(xyz_mesh, filaments, currents):
    labels, turns, vertices = zip(*filaments)
    field = torch.zeros(xyz_mesh.shape, dtype=torch.float64, device=device)
    loop_through_coils(field, xyz_mesh, vertices, labels, turns, currents)
    return field.cpu().numpy()
