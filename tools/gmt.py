"""rFactor 2 (gMotor 2) GMT meshes: a writer, and a reader for checking what it wrote.

No open-source GMT writer exists and the format isn't documented; this one is built from Studio 397's own sample files
(ModDev/Vehicles/SkipBarber/maps, rFactor 2's SDK), checked field by field against them, with the layout notes of the
MIT-licensed rF2 GMT Viewer (github.com/haunetal1990/rf2-gmt-viewer) as the starting point. Little-endian throughout;
a "stored offset" is where the data starts minus 4 (every file does it).

    0x000  u32   stored offset of the material section (its u32 count)
    0x004  u32   0x04000000
    0x008  f32   the box's 8 corners, twice: (x0 y0 z0) (x0 y1 z0) (x1 y1 z0) (x1 y0 z0), then the same at z1
    0x0c8  f32   box min, box max
    0x0e0  f32   radius (the farthest vertex from the box centre), then the box centre, twice
    0x104  f32   10000
    0x114  f32   the object's position (its vertices are relative to it)
    0x13c  u32   (count, stored offset) x 6: vertices, indices, sub-meshes, faces, planes, bones
    0x17c  char  the object's name (64)
    0x1bc        a 16-byte tag, the same in every file
    0x378        sub-mesh records (156 bytes: [0] 16512, [1] vertex count, [3] index count, [6] first vertex,
                 [8] first index, [9] material, [24] the material section's stored offset)
                 faces (32: u16 x3 vertex indices, u16 plane, u32 sub-mesh, u32 face number, f32 x3 centroid,
                 f32 the farthest corner from the centroid)
                 planes (16: f32 x3 the face's outward normal, u32 1)
                 vertices (96: f32 x3 position, x3 normal, u32 colour BGRA, u32 0xffffffff, u8 x4 bones, u8 x3 weights
                 and their count, f32 x3 tangent, x3 binormal, f32 x2 x4 the UV sets, v = -v of OpenGL)
                 indices (u16, relative to the sub-mesh's first vertex)
                 materials (u32 count, then each: char[64] name, colours, +148 char[16] shader, +256 u32 stage count,
                 180-byte stages: char[64] texture file, +72 u32 frames, +76 u32 stage type, +88 u32 stage index)

rFactor 2 is Y-up with +X to the left and +Z backwards, and its triangles go clockwise seen from their front.
"""
import base64
import struct

import numpy as np

TAG = bytes.fromhex("c8cfd2d8ced8e6c3d6ded8bebbabc190")
HEADER = 0x378
SUBMESH, FACE, PLANE, VERTEX = 156, 32, 16, 96
SUBMESH_FLAGS = 16512
MAX_VERTS = 65535                  # the face table's indices are 16-bit

# A one-texture L2DIFFUSET0 material, as Studio 397's sample writes it (RTER_CGAUGES.GMT, "RTER_RPM"): name, colours,
# blending, shader, one stage. Only the name and the texture file are changed.
_DIFFUSE_RECORD = base64.b64decode(
    "UlRFUl9SUE0AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAMgkGgAAIA/AACAPwAAgD8AAIA/"
    "AACAPwAAgD8AAIA/AACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAAAAAAAAAAIA/AgAAAAEAAAAAAIA/AAAAAEwyRElGRlVTRVQwAE5MWQAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAgEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAEAAABSVEVSX1JQTS5UR0EAQVNTLkREUwDfGAD03xgAIJnrAAAA6wAAEAAAWvzCd1vLDHeQIQAALOAYADTgGAAIAAAAGgAAAP////8BAAAA"
    "AQAAAAMAAAAAAIA/AAAAAAAAAAAAAAAAAQAAAAAAAAAAAIA/AAAAAM3MzD1mZmY/AACgQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAA=")
assert len(_DIFFUSE_RECORD) == 440


def _name(s, n):
    b = s.encode("ascii")[:n - 1]
    return b + b"\0" * (n - len(b))


def material_record(name, texture):
    r = bytearray(_DIFFUSE_RECORD)
    r[0:64] = _name(name, 64)
    r[260:324] = _name(texture, 64)
    return bytes(r)


def _tangents(p, n, uv, tris):
    """Per-vertex tangent and binormal from the UVs (Lengyel), made perpendicular to the normal."""
    t = np.zeros_like(p)
    bt = np.zeros_like(p)
    p0, p1, p2 = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
    w0, w1, w2 = uv[tris[:, 0]], uv[tris[:, 1]], uv[tris[:, 2]]
    e1, e2, d1, d2 = p1 - p0, p2 - p0, w1 - w0, w2 - w0
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(r) < 1e-12, 1e-12, r)
    ft = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / r[:, None]
    fb = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / r[:, None]
    for k in range(3):
        np.add.at(t, tris[:, k], ft)
        np.add.at(bt, tris[:, k], fb)
    t -= n * (t * n).sum(1)[:, None]
    ln = np.linalg.norm(t, axis=1)
    bad = ln < 1e-8
    t[bad] = np.cross(n[bad], [0.0, 1.0, 0.0]) + np.cross(n[bad], [1.0, 0.0, 0.0]) * 1e-3
    t /= np.linalg.norm(t, axis=1)[:, None]
    b = np.cross(n, t)
    b *= np.where((b * bt).sum(1) < 0, -1.0, 1.0)[:, None]
    return t, b


def write(path, name, position, meshes, materials):
    """Write a GMT.

    name      the object's name (as the .gen file's MeshFile and the instance know it)
    position  (3,) the object's position in rF2 coordinates; the meshes' points are relative to it
    meshes    [(points (n,3), normals (n,3), uv (n,2) OpenGL, triangles (m,3) clockwise, material index)], rF2 frame
    materials [(material name, texture file)]
    """
    subs = [m for m in meshes if len(m[3])]
    P = np.vstack([m[0] for m in subs]).astype(np.float64)
    if len(P) > MAX_VERTS or sum(len(m[3]) for m in subs) > MAX_VERTS:
        raise ValueError("%s: %d vertices / %d triangles, over the GMT face table's %d" % (
            name, len(P), sum(len(m[3]) for m in subs), MAX_VERTS))
    N = np.vstack([m[1] for m in subs]).astype(np.float64)
    N /= np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
    UV = np.vstack([m[2] for m in subs]).astype(np.float64)
    first_v, first_i, tris_abs, sub_of = [], [], [], []
    v0 = i0 = 0
    for s, m in enumerate(subs):
        first_v.append(v0)
        first_i.append(i0)
        tris_abs.append(np.asarray(m[3], np.int64) + v0)
        sub_of.append(np.full(len(m[3]), s))
        v0 += len(m[0])
        i0 += 3 * len(m[3])
    T = np.vstack(tris_abs)
    S = np.concatenate(sub_of)
    vc, fc, ic, mc = len(P), len(T), 3 * len(T), len(subs)
    tan, binorm = _tangents(P, N, UV, T)

    # layout
    o_sub = HEADER
    o_face = o_sub + mc * SUBMESH
    o_plane = o_face + fc * FACE
    o_vert = o_plane + fc * PLANE
    o_index = o_vert + vc * VERTEX
    o_mat = o_index + ic * 2                     # the material section: u32 count, then the records
    mat_stored = o_mat - 4

    out = bytearray(HEADER)
    lo, hi = P.min(0), P.max(0)
    centre = (lo + hi) / 2
    corners = [(lo[0], lo[1], lo[2]), (lo[0], hi[1], lo[2]), (hi[0], hi[1], lo[2]), (hi[0], lo[1], lo[2]),
               (lo[0], lo[1], hi[2]), (lo[0], hi[1], hi[2]), (hi[0], hi[1], hi[2]), (hi[0], lo[1], hi[2])]
    struct.pack_into("<II", out, 0, mat_stored, 0x04000000)
    struct.pack_into("<48f", out, 0x008, *[c for corner in corners * 2 for c in corner])
    struct.pack_into("<6f", out, 0x0c8, *lo, *hi)
    struct.pack_into("<7f", out, 0x0e0, float(np.linalg.norm(P - centre, axis=1).max()), *centre, *centre)
    struct.pack_into("<f", out, 0x104, 10000.0)
    struct.pack_into("<3f", out, 0x114, *position)
    struct.pack_into("<12I", out, 0x13c, vc, o_vert - 4, ic, o_index - 4, mc, o_sub - 4, fc, o_face - 4, fc, o_plane - 4,
                     0, o_vert - 4)
    out[0x17c:0x1bc] = _name(name, 64)
    out[0x1bc:0x1cc] = TAG

    for s, m in enumerate(subs):
        r = [0] * 39
        r[0], r[1], r[3], r[6], r[8], r[9], r[24] = (SUBMESH_FLAGS, len(m[0]), 3 * len(m[3]), first_v[s], first_i[s],
                                                     m[4], mat_stored)
        out += struct.pack("<39I", *r)

    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    cent = (a + b + c) / 3
    rad = np.maximum(np.maximum(np.linalg.norm(a - cent, axis=1), np.linalg.norm(b - cent, axis=1)),
                     np.linalg.norm(c - cent, axis=1))
    cr = -np.cross(b - a, c - a)                   # clockwise triangles: their outward normal
    cr /= np.maximum(np.linalg.norm(cr, axis=1), 1e-12)[:, None]
    face = np.zeros(fc, dtype=[("i", "<u2", 3), ("plane", "<u2"), ("sub", "<u4"), ("no", "<u4"), ("c", "<f4", 3),
                               ("r", "<f4")])
    face["i"], face["plane"], face["sub"], face["no"], face["c"], face["r"] = T, np.arange(fc) % 65536, S, np.arange(fc), cent, rad
    out += face.tobytes()
    plane = np.zeros(fc, dtype=[("n", "<f4", 3), ("k", "<u4")])
    plane["n"], plane["k"] = cr, 1
    out += plane.tobytes()

    vert = np.zeros(vc, dtype=[("p", "<f4", 3), ("n", "<f4", 3), ("col", "<u4"), ("col2", "<u4"), ("bones", "u1", 4),
                               ("w", "u1", 4), ("t", "<f4", 3), ("b", "<f4", 3), ("uv", "<f4", 8)])
    uvd = np.column_stack([UV[:, 0], -UV[:, 1]])
    vert["p"], vert["n"], vert["col"], vert["col2"] = P, N, 0xffffffff, 0xffffffff
    vert["w"] = (255, 0, 0, 0)
    vert["t"], vert["b"] = tan, binorm
    vert["uv"] = np.column_stack([uvd, uvd, np.zeros((vc, 4))])
    out += vert.tobytes()
    for s, m in enumerate(subs):
        out += np.asarray(m[3], "<u2").ravel().tobytes()

    out += struct.pack("<I", len(materials))
    for mname, tex in materials:
        out += material_record(mname, tex)
    with open(path, "wb") as f:
        f.write(out)
    return dict(vertices=vc, triangles=fc, submeshes=mc, bytes=len(out))


def read(path):
    """Read a GMT back: the header fields, sub-meshes, triangles (from the index buffer), materials. For checks."""
    b = open(path, "rb").read()
    vc, voff, ic, ioff, mc, moff, fc, foff, kc, koff, bc, boff = struct.unpack_from("<12I", b, 0x13c)
    out = dict(name=b[0x17c:0x1bc].split(b"\0")[0].decode("ascii", "replace"), tag_ok=b[0x1bc:0x1cc] == TAG,
               position=struct.unpack_from("<3f", b, 0x114), box=(struct.unpack_from("<3f", b, 0xc8), struct.unpack_from("<3f", b, 0xd4)),
               radius=struct.unpack_from("<f", b, 0xe0)[0], counts=dict(v=vc, i=ic, m=mc, f=fc, k=kc, b=bc))
    V = np.frombuffer(b, np.uint8, vc * VERTEX, voff + 4).reshape(vc, VERTEX)
    out["points"] = V[:, 0:12].copy().view("<f4").reshape(vc, 3)
    out["normals"] = V[:, 12:24].copy().view("<f4").reshape(vc, 3)
    out["uv"] = V[:, 64:72].copy().view("<f4").reshape(vc, 2) * (1, -1)
    idx = np.frombuffer(b, "<u2", ic, ioff + 4).astype(np.int64)
    subs, tris = [], []
    for m in range(mc):
        r = struct.unpack_from("<39I", b, moff + 4 + m * SUBMESH)
        subs.append(dict(vertices=r[1], indices=r[3], first_vertex=r[6], first_index=r[8], material=r[9], mat_offset=r[24]))
        tris.append(idx[r[8]:r[8] + r[3]].reshape(-1, 3) + r[6])
    out["submeshes"], out["triangles"] = subs, np.vstack(tris) if tris else np.zeros((0, 3), int)
    mats = []
    p = struct.unpack_from("<I", b, 0)[0] + 4
    n = struct.unpack_from("<I", b, p)[0]
    p += 4
    for _ in range(n):
        ns = struct.unpack_from("<I", b, p + 256)[0]
        stages, q = [], p + 260
        for _ in range(ns):
            frames = struct.unpack_from("<I", b, q + 72)[0]
            stages.append(b[q:q + 64].split(b"\0")[0].decode("ascii", "replace"))
            q += 180 if frames <= 1 else 192 + 4 * frames
        mats.append(dict(name=b[p:p + 64].split(b"\0")[0].decode("ascii", "replace"),
                         shader=b[p + 148:p + 164].split(b"\0")[0].decode("ascii", "replace"), textures=stages))
        p = q
    out["materials"], out["size_ok"] = mats, p == len(b)
    return out
