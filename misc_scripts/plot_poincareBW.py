"""Replot the 360 degree-labelled Poincaré sections of an archived run."""
import os
import sys
# Allow running from any subdirectory: resolve the project root relative to this file
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

import matplotlib.pyplot as plt
from illiad.io import IOHandler
from illiad.mesh import Mesh
from illiad.plotting import poincare_figure


# DEFINE OUTPUT DIRECTORY #
#OUTPUT_DIR = f"It-{CURRENT_TOR*1000:04.0f}_Ih-{CURRENT_HEL*1000:04.0f}_SEMI-IDEAL_{SPINS:04d}sp_LSODA5e8"
#OUTPUT_DIR = "AcceptedIota5_500spins_103Lines"
#OUTPUT_DIR = "It-0486_Ih-0790_1500sp_LSODA2p49e8"
OUTPUT_DIR = "AcceptedIota3_1500spins_atole-9"

def main():
    ## SET UP RUN DIRECTORY (*DATA AND PLOTS WILL BE OVERWRITTEN IF THE DIRECTORY ALREADY EXISTS!*)
    simIO = IOHandler(OUTPUT_DIR)
    simIO.startLog()

    b_hidra = Mesh(R0=0.72, a=0.19)

    for phi_deg in range(1, 361):
        data = simIO.loadNumpyData(f"Poincare_{phi_deg:03d}.npy")
        figure = poincare_figure(data, phi_deg, b_hidra.a)
        simIO.saveFig(f"Poincare/poincare_{phi_deg:03d}.png")
        plt.close(figure)

if __name__ == "__main__":
    main()
