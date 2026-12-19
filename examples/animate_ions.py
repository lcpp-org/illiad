"""Run with the viewer and export extras after completing ion transport."""

from illiad.stages import StagePaths
from illiad.visualization import animate_ions


if __name__ == "__main__":
    run = StagePaths("HIDRA", "standard", "EXAMPLE_BFIELD", "EXAMPLE_PROFILE", "typ-001")
    animate_ions(run)
    animate_ions(run, history="path", fps=60, frame_stride=2,
                 resolution=(1920, 1080), output="IonTraceAnim.mp4")
