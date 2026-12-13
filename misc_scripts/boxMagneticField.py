from pathlib import Path

import numpy as np

from illiad.fieldsolver import _coil_mesh
from illiad.mesh import Mesh


def returnMesh():
    return _coil_mesh([191, 180, 360], [0, 1, 5], 0.72, 0.19)


def main():
    points_mm = np.loadtxt("input_files/large_box.csv", delimiter=",", skiprows=1, ndmin=2)
    field = Mesh()
    field.setErrorField()
    field.loadCartesianField("input_files/It3500_Ih0000_Iv000_1p000_1p000_64bit.npy", errField=True)

    # ILLIAD coordinates to Tokamak Energy coordinates.
    c, s = np.cos(np.deg2rad(18)), np.sin(np.deg2rad(18))
    rotation = np.array([[-c, -s, 0], [-s, c, 0], [0, 0, -1]])
    points = (points_mm / 1000) @ rotation.T
    vectors = np.array([field.interpField(point)[0] for point in points]) @ rotation
    csv_rows = np.column_stack((np.arange(len(vectors)), vectors, np.linalg.norm(vectors, axis=1)))
    output = Path("output/boxMagneticField.csv")
    output.parent.mkdir(exist_ok=True)
    np.savetxt(output, csv_rows, delimiter=",", header=",Bx,By,Bz,B", comments="",
               fmt=("%d", "%.17g", "%.17g", "%.17g", "%.17g"))


if __name__ == "__main__":
    main()
