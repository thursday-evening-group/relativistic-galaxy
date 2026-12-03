"""Write galaxy_snapshot.npz, the copy of the browser's galaxy that the analysis and figure scripts read.

galaxy_model.py builds the synthetic Andromeda point for point as the browser does; the browser keeps it in single
precision, so the snapshot does too.  Run from this folder:  python3 make_snapshot.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import galaxy_model  # noqa: E402

xyz, lnA, lnT, parts = galaxy_model.build_galaxy(1_000_000)
names = [p[0] for p in parts]
ends = [p[1] for p in parts]
pos = np.column_stack([xyz, lnA]).astype(np.float32)
np.savez_compressed(Path(__file__).resolve().parent / "galaxy_snapshot.npz", pos=pos, lnT=np.asarray(lnT, np.float32),
                    part_names=np.array(names), part_ends=np.array(ends))
print(len(pos), "stars;", ", ".join(f"{n} {e}" for n, e in zip(names, ends)))
