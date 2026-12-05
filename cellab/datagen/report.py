"""Print a summary of a mined dataset directory:  python -m datagen.report <dir>"""
import os
import sys

import numpy as np


def main():
    d = sys.argv[1]
    for name in ("train", "val", "test", "ood", "unresolved"):
        p = os.path.join(d, f"{name}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        n = len(z["X"])
        if "y" in z:
            y = z["y"]
            print(f"{name:10s} n={n:7d}  y=0: {(y == 0).sum():7d} ({100 * (y == 0).mean():.1f}%)  y=1: {(y == 1).sum():7d}  "
                  f"X{z['X'].shape} {z['X'].dtype}  density {z['densitate'].min():.3f}-{z['densitate'].max():.3f}")
        else:
            print(f"{name:10s} n={n}")


if __name__ == "__main__":
    main()
