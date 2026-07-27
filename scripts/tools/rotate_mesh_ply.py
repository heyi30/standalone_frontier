#!/usr/bin/env python3
"""Rotate a triangle-mesh PLY (with faces) using the same convention as rotate_gs.py.

Example:
  python rotate_mesh_ply.py --input mesh.ply --output mesh_rot.ply --rx -90
"""

from __future__ import annotations

import argparse
import struct
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R


def _parse_header(f):
    header = b""
    while True:
        line = f.readline()
        if not line:
            break
        header += line
        if line.strip() == b"end_header":
            break
    return header.decode("ascii", errors="replace")


def _write_header(f, header_lines):
    for line in header_lines:
        f.write((line + "\n").encode("ascii"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Rotate a mesh PLY.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--rx", type=float, default=0.0)
    parser.add_argument("--ry", type=float, default=0.0)
    parser.add_argument("--rz", type=float, default=0.0)
    parser.add_argument("--rotation-order", type=str, default="xyz")
    args = parser.parse_args()

    rot = R.from_euler(args.rotation_order, [args.rx, args.ry, args.rz], degrees=True).as_matrix()

    with open(args.input, "rb") as fin, open(args.output, "wb") as fout:
        header = _parse_header(fin)
        header_lines = header.strip().split("\n")

        vertex_count = 0
        face_count = 0
        vertex_props = []  # list of (name, type)
        face_vertex_indices_type = "uint8"  # default in PLY for list count
        face_index_type = "int"  # default
        new_header_lines = []

        i = 0
        while i < len(header_lines):
            line = header_lines[i]
            if line.startswith("element vertex"):
                vertex_count = int(line.split()[-1])
                new_header_lines.append(line)
            elif line.startswith("element face"):
                face_count = int(line.split()[-1])
                new_header_lines.append(line)
            elif line.startswith("property list"):
                # face list definition, keep as-is
                parts = line.split()
                face_vertex_indices_type = parts[2]
                face_index_type = parts[3]
                new_header_lines.append(line)
            elif line.startswith("property ") and vertex_count > 0 and not line.startswith("property list"):
                parts = line.split()
                vertex_props.append((parts[-1], parts[-2]))
                new_header_lines.append(line)
            else:
                new_header_lines.append(line)
            i += 1

        _write_header(fout, new_header_lines)

        if vertex_count == 0:
            print("Error: no vertices found")
            return 1

        dtype_map = {
            "char": ("b", 1),
            "uchar": ("B", 1),
            "short": ("h", 2),
            "ushort": ("H", 2),
            "int": ("i", 4),
            "uint": ("I", 4),
            "float": ("f", 4),
            "double": ("d", 8),
        }

        vertex_fmt = "<"
        for name, typ in vertex_props:
            fmt, size = dtype_map[typ]
            vertex_fmt += fmt

        vertex_size = struct.calcsize(vertex_fmt)
        prop_names = [p[0] for p in vertex_props]

        # Read and rotate vertices
        for _ in range(vertex_count):
            raw = fin.read(vertex_size)
            values = list(struct.unpack(vertex_fmt, raw))
            x_idx = prop_names.index("x")
            y_idx = prop_names.index("y")
            z_idx = prop_names.index("z")
            p = np.array([values[x_idx], values[y_idx], values[z_idx]])
            rp = rot @ p
            values[x_idx] = rp[0]
            values[y_idx] = rp[1]
            values[z_idx] = rp[2]

            if "nx" in prop_names and "ny" in prop_names and "nz" in prop_names:
                nx_idx = prop_names.index("nx")
                ny_idx = prop_names.index("ny")
                nz_idx = prop_names.index("nz")
                n = np.array([values[nx_idx], values[ny_idx], values[nz_idx]])
                rn = rot @ n
                values[nx_idx] = rn[0]
                values[ny_idx] = rn[1]
                values[nz_idx] = rn[2]

            fout.write(struct.pack(vertex_fmt, *values))

        # Copy faces unchanged
        count_fmt, count_size = dtype_map[face_vertex_indices_type]
        idx_fmt, idx_size = dtype_map[face_index_type]
        for _ in range(face_count):
            count_bytes = fin.read(count_size)
            if not count_bytes:
                break
            count = struct.unpack("<" + count_fmt, count_bytes)[0]
            face_data = fin.read(count * idx_size)
            fout.write(count_bytes)
            fout.write(face_data)

    print(f"Rotated mesh saved to: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
