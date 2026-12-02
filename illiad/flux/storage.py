"""Small disk caches for flux geometry; only one row remains resident."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np


class GeometryRows:
    def __init__(self, count, *, shape=None, surfaces=None, directory=None):
        self.count, self.shape, self.surfaces = count, shape, surfaces
        self.directory = TemporaryDirectory(prefix='illiad-flux-', dir=directory)
        self.index, self.row = None, None

    def flush(self):
        if self.index is None:
            return
        path = Path(self.directory.name)/f'{self.index}.npz'
        if self.shape is None:
            np.savez(path, **{str(i): a for i, a in enumerate(self.row) if a is not None})
        else:
            self.row.flush()
        self.index, self.row = None, None

    def __getitem__(self, index):
        if not 0 <= index < self.count:
            raise IndexError(index)
        if index != self.index:
            self.flush()
            path = Path(self.directory.name)/f'{index}.npz'
            if self.shape is None:
                row = [None]*self.surfaces
                if path.exists():
                    with np.load(path) as saved:
                        for key in saved.files:
                            row[int(key)] = saved[key]
            else:
                path = path.with_suffix('.npy')
                if path.exists():
                    row = np.load(path, mmap_mode='r+')
                else:
                    row = np.lib.format.open_memmap(path, mode='w+', dtype=float, shape=self.shape)
                    row[:] = np.nan
            self.index, self.row = index, row
        return self.row

    def close(self):
        self.row, self.index = None, None
        self.directory.cleanup()

    def __del__(self):
        if hasattr(self, 'directory'):
            self.close()
