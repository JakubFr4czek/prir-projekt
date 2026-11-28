#!/usr/bin/env python3
"""Compares the masks of two engines, e.g. `python3 tools/compare.py out/seq out/omp`.

Every mask_*.pgm of the reference directory must exist in the tested directory and be identical
to it. The script prints each difference and exits with code 1 if it finds any. Differences near
the border are counted separately, because they have other causes than those inside the image.
"""

import sys
from pathlib import Path

import numpy as np

BORDER = 2  # width in pixels of the band along the edges of the image counted as the border


def read_pgm(path):
    """Reads a gray8 PGM (P5, maximum 255); the header may contain comments starting with '#'."""
    data = path.read_bytes()
    tokens, pos = [], 0
    while len(tokens) < 4:
        while pos < len(data) and data[pos : pos + 1].isspace():
            pos += 1
        if data[pos : pos + 1] == b"#":
            while pos < len(data) and data[pos : pos + 1] != b"\n":
                pos += 1
            continue
        start = pos
        while pos < len(data) and not data[pos : pos + 1].isspace():
            pos += 1
        tokens.append(data[start:pos])
    magic, width, height, maxval = tokens[0], int(tokens[1]), int(tokens[2]), int(tokens[3])
    if magic != b"P5" or maxval != 255:
        raise ValueError(f"{path}: not a gray8 PGM")
    pos += 1  # exactly one whitespace character follows the maximum value
    pixels = np.frombuffer(data, dtype=np.uint8, count=width * height, offset=pos)
    return pixels.reshape(height, width)


def edge_iou(ref, test):
    """Intersection over union of the edge pixels, TP / (TP + FP + FN); two empty masks give 1."""
    ref_edges, test_edges = ref == 255, test == 255
    union = int((ref_edges | test_edges).sum())
    return 1.0 if union == 0 else int((ref_edges & test_edges).sum()) / union


def compare(name, ref, test):
    """Returns a description of the differences between two masks, or None if they are equal."""
    if ref.shape != test.shape:
        return f"{name}: size {test.shape[1]}x{test.shape[0]} instead of {ref.shape[1]}x{ref.shape[0]}"
    diff = ref != test
    n_diff = int(diff.sum())
    if n_diff == 0:
        return None
    border = np.zeros_like(diff)
    border[:BORDER, :] = border[-BORDER:, :] = border[:, :BORDER] = border[:, -BORDER:] = True
    ys, xs = np.nonzero(diff)
    return (
        f"{name}: different = {n_diff}, at the border = {int((diff & border).sum())}, "
        f"first (x={xs[0]}, y={ys[0]}), edge IoU = {edge_iou(ref, test):.4f}"
    )


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: compare.py <reference mask directory> <tested mask directory>")
    ref_dir, test_dir = Path(sys.argv[1]), Path(sys.argv[2])
    names = sorted(path.name for path in ref_dir.glob("mask_*.pgm"))
    if not names:
        sys.exit(f"{ref_dir}: no mask_*.pgm files")

    problems = 0
    for name in names:
        if not (test_dir / name).is_file():
            print(f"{name}: missing in {test_dir}")
            problems += 1
            continue
        report = compare(name, read_pgm(ref_dir / name), read_pgm(test_dir / name))
        if report:
            print(report)
            problems += 1
    known = set(names)
    extra = sorted(path.name for path in test_dir.glob("mask_*.pgm") if path.name not in known)
    for name in extra:
        print(f"{name}: missing in {ref_dir}")
    problems += len(extra)

    if problems:
        print(f"{problems} of {len(names) + len(extra)} masks differ")
        sys.exit(1)
    print(f"all {len(names)} masks are identical")


if __name__ == "__main__":
    main()
