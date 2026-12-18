"""Треугольные 3D-сетки: импорт/экспорт STL и OBJ, преобразования, геометрические свойства,
упрощение, а также построение поверхности всего самолёта (крыло, оперение, фюзеляж, гондолы).

Система координат самолёта (связанная): x — от носа к хвосту, y — на правую консоль, z — вверх, м.
"""
from __future__ import annotations

import base64
import io
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geometry import Planform, naca4


@dataclass
class Mesh:
    vertices: np.ndarray                      # (n, 3)
    faces: np.ndarray                         # (m, 3) int
    name: str = "mesh"
    kind: str = "body"                        # wing | htail | vtail | body | nacelle | store | visual
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------ свойства
    @property
    def tri(self) -> np.ndarray:
        return self.vertices[self.faces]                 # (m, 3, 3)

    def face_normals(self, unit=True):
        t = self.tri
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        if not unit:
            return n
        L = np.linalg.norm(n, axis=1, keepdims=True)
        return n / np.where(L > 0, L, 1)

    def face_areas(self):
        return 0.5 * np.linalg.norm(self.face_normals(False), axis=1)

    def centroids(self):
        return self.tri.mean(1)

    def vertex_normals(self):
        vn = np.zeros_like(self.vertices)
        fn = self.face_normals(False)
        for k in range(3):
            np.add.at(vn, self.faces[:, k], fn)
        L = np.linalg.norm(vn, axis=1, keepdims=True)
        return vn / np.where(L > 0, L, 1)

    def area(self) -> float:
        return float(self.face_areas().sum())

    def volume(self) -> float:
        t = self.tri
        return float(abs(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()) / 6)

    def bounds(self):
        return self.vertices.min(0), self.vertices.max(0)

    def is_closed(self) -> bool:
        e = np.sort(np.concatenate([self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]]), 1)
        _, cnt = np.unique(e, axis=0, return_counts=True)
        return bool(np.all(cnt == 2))

    def properties(self, axis: int = 0) -> dict:
        """Геометрические характеристики (для оценки сопротивления и волнового кризиса)."""
        lo, hi = self.bounds()
        L = float(hi[axis] - lo[axis])
        V = self.volume()
        A = self.section_areas(axis)
        a_max = float(max(A)) if len(A) else 0.0
        d_eq = math.sqrt(4 * a_max / math.pi) if a_max > 0 else max(float((hi - lo)[1:].max()), 1e-6)
        return {"length_m": L, "wetted_area_m2": self.area(), "volume_m3": V,
                "max_section_area_m2": a_max, "equivalent_diameter_m": d_eq,
                "fineness": L / d_eq if d_eq > 0 else 0.0,
                "bbox_min": lo.tolist(), "bbox_max": hi.tolist(),
                "n_vertices": len(self.vertices), "n_faces": len(self.faces), "closed": self.is_closed()}

    def section_area(self, x0: float, axis: int = 0) -> float:
        """Площадь поперечного сечения замкнутой сетки плоскостью x_axis = x0
        (контур из отрезков пересечения, ориентация по нормалям, формула Гаусса)."""
        t = self.tri
        d = t[:, :, axis] - x0
        cross_mask = (d.min(1) < 0) & (d.max(1) > 0)
        if not cross_mask.any():
            return 0.0
        t, d = t[cross_mask], d[cross_mask]
        n = self.face_normals(False)[cross_mask]
        o = [k for k in range(3) if k != axis]
        pts = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            di, dj = d[:, i], d[:, j]
            ok = (di * dj) < 0
            w = np.where(ok, di / np.where(ok, di - dj, 1), 0)
            p = t[:, i] + (t[:, j] - t[:, i]) * w[:, None]
            pts.append((ok, p[:, o]))
        P, Q = np.zeros((len(t), 2)), np.zeros((len(t), 2))
        filled = np.zeros(len(t), bool)
        for ok, p in pts:
            first = ok & ~filled
            P[first] = p[first]
            second = ok & filled
            Q[second] = p[second]
            filled |= ok
        e = np.zeros(3)
        e[axis] = 1.0
        tang = np.cross(e, n)[:, o]
        seg = Q - P
        sgn = np.sign((seg * tang).sum(1))
        cr = P[:, 0] * Q[:, 1] - P[:, 1] * Q[:, 0]
        return float(abs(0.5 * (sgn * cr).sum()))

    def section_areas(self, axis: int = 0, n: int = 40):
        lo, hi = self.bounds()
        if hi[axis] - lo[axis] <= 0:
            return np.zeros(0)
        xs = np.linspace(lo[axis], hi[axis], n + 2)[1:-1]
        return np.array([self.section_area(x, axis) for x in xs])

    # -------------------------------------------------------- преобразования
    def copy(self, **kw) -> "Mesh":
        d = dict(vertices=self.vertices.copy(), faces=self.faces.copy(), name=self.name, kind=self.kind,
                 meta=dict(self.meta))
        d.update(kw)
        return Mesh(**d)

    def transformed(self, scale=1.0, rotation_deg=(0.0, 0.0, 0.0), translation=(0.0, 0.0, 0.0)) -> "Mesh":
        rx, ry, rz = (math.radians(a) for a in rotation_deg)
        Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
        Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
        Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
        sc = np.broadcast_to(np.asarray(scale, float), (3,))
        v = (self.vertices * sc) @ (Rz @ Ry @ Rx).T + np.asarray(translation, float)
        f = self.faces if np.prod(np.sign(sc)) > 0 else self.faces[:, ::-1]
        return self.copy(vertices=v, faces=f.copy())

    def mirrored_y(self) -> "Mesh":
        v = self.vertices * np.array([1.0, -1.0, 1.0])
        return self.copy(vertices=v, faces=self.faces[:, ::-1].copy())

    def merged_vertices(self, tol=1e-7) -> "Mesh":
        key = np.round(self.vertices / tol).astype(np.int64)
        _, idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        f = inv.reshape(-1)[self.faces]
        good = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
        return self.copy(vertices=self.vertices[idx], faces=f[good])

    def oriented_outward(self) -> "Mesh":
        """Для замкнутой сетки: нормали наружу (знак объёма)."""
        t = self.tri
        sv = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()
        return self if sv >= 0 else self.copy(faces=self.faces[:, ::-1].copy())

    def decimated(self, target_faces: int) -> "Mesh":
        """Упрощение кластеризацией вершин по равномерной решётке (для панельного метода)."""
        if len(self.faces) <= target_faces:
            return self
        lo, hi = self.bounds()
        ext = np.maximum(hi - lo, 1e-9)
        cell = (ext.prod() / (target_faces / 2.0)) ** (1 / 3)
        for _ in range(12):
            key = np.floor((self.vertices - lo) / cell).astype(np.int64)
            _, inv = np.unique(key, axis=0, return_inverse=True)
            inv = inv.reshape(-1)
            f = inv[self.faces]
            good = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
            f = np.unique(np.sort(f[good], 1), axis=0, return_index=True)[1]
            nf = len(f)
            if nf <= target_faces * 1.15:
                break
            cell *= 1.15
        cnt = np.bincount(inv)
        v = np.zeros((inv.max() + 1, 3))
        np.add.at(v, inv, self.vertices)
        v /= np.maximum(cnt, 1)[:, None]
        f = inv[self.faces]
        good = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
        f = f[good]
        _, ui = np.unique(np.sort(f, 1), axis=0, return_index=True)
        f = f[np.sort(ui)]
        used = np.unique(f)
        remap = -np.ones(len(v), int)
        remap[used] = np.arange(len(used))
        return self.copy(vertices=v[used], faces=remap[f])


# ---------------------------------------------------------------- импорт / экспорт
def _read_stl(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * n == len(data):
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                                count=n, offset=84)
            tri = rec["v"].astype(float)
            return tri.reshape(-1, 3), np.arange(3 * n).reshape(-1, 3)
    txt = data.decode("utf-8", "replace")
    if "vertex" not in txt:
        raise ValueError("STL: не найдено ни одной вершины")
    vs = [list(map(float, ln.split()[1:4])) for ln in txt.splitlines() if ln.strip().startswith("vertex")]
    v = np.array(vs, float)
    if len(v) % 3:
        raise ValueError("STL: число вершин не кратно 3")
    return v, np.arange(len(v)).reshape(-1, 3)


def _read_obj(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    vs, fs = [], []
    for ln in data.decode("utf-8", "replace").splitlines():
        p = ln.split()
        if not p:
            continue
        if p[0] == "v":
            vs.append([float(x) for x in p[1:4]])
        elif p[0] == "f":
            idx = [int(x.split("/")[0]) for x in p[1:]]
            idx = [i - 1 if i > 0 else len(vs) + i for i in idx]
            for k in range(1, len(idx) - 1):                 # триангуляция веером
                fs.append([idx[0], idx[k], idx[k + 1]])
    if not vs or not fs:
        raise ValueError("OBJ: нет вершин или граней")
    return np.array(vs, float), np.array(fs, int)


def load_mesh(source: str | Path | bytes, fmt: str | None = None, name: str | None = None,
              units: str = "m") -> Mesh:
    """Загрузка STL (двоичный/текстовый) или OBJ из файла или байтов. units: m | mm | cm | in | ft."""
    if isinstance(source, (str, Path)):
        p = Path(source)
        data = p.read_bytes()
        fmt = fmt or p.suffix.lower().lstrip(".")
        name = name or p.stem
    else:
        data = source
    fmt = (fmt or "stl").lower()
    if fmt == "stl":
        v, f = _read_stl(data)
    elif fmt == "obj":
        v, f = _read_obj(data)
    else:
        raise ValueError(f"Неподдерживаемый формат 3D-модели: {fmt} (поддерживаются STL и OBJ)")
    k = {"m": 1.0, "mm": 1e-3, "cm": 1e-2, "in": 0.0254, "ft": 0.3048}.get(units)
    if k is None:
        raise ValueError("units: m | mm | cm | in | ft")
    if not np.all(np.isfinite(v)):
        raise ValueError("3D-модель содержит некорректные координаты")
    m = Mesh(v * k, f.astype(int), name or "model").merged_vertices(1e-6 * max(np.ptp(v * k, 0).max(), 1e-9))
    if len(m.faces) == 0:
        raise ValueError("3D-модель не содержит граней")
    return m


def load_mesh_base64(data: str, fmt: str, name: str = "model", units: str = "m") -> Mesh:
    return load_mesh(base64.b64decode(data), fmt, name, units)


def save_stl(meshes, path: str | Path, binary: bool = True):
    meshes = [meshes] if isinstance(meshes, Mesh) else list(meshes)
    tri = np.concatenate([m.tri for m in meshes])
    nrm = np.concatenate([m.face_normals() for m in meshes])
    if binary:
        buf = io.BytesIO()
        buf.write(b"AeroCalc STL".ljust(80, b" "))
        buf.write(struct.pack("<I", len(tri)))
        rec = np.zeros(len(tri), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
        rec["n"], rec["v"] = nrm, tri
        buf.write(rec.tobytes())
        Path(path).write_bytes(buf.getvalue())
    else:
        out = ["solid aerocalc"]
        for n, t in zip(nrm, tri):
            out.append(f" facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}\n  outer loop")
            out += [f"   vertex {p[0]:.6e} {p[1]:.6e} {p[2]:.6e}" for p in t]
            out.append("  endloop\n endfacet")
        out.append("endsolid aerocalc")
        Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")
    return str(path)


def save_obj(meshes, path: str | Path):
    meshes = [meshes] if isinstance(meshes, Mesh) else list(meshes)
    out, off = ["# AeroCalc"], 1
    for m in meshes:
        out.append(f"o {m.name}")
        out += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in m.vertices]
        out += [f"f {a + off} {b + off} {c + off}" for a, b, c in m.faces]
        off += len(m.vertices)
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------- геометрия самолёта
def _grid_faces(n_rows: int, n_cols: int, closed_cols: bool = False):
    """Грани для сетки вершин n_rows × n_cols (строки — сечения)."""
    f = []
    cols = n_cols if closed_cols else n_cols - 1
    for i in range(n_rows - 1):
        for j in range(cols):
            a, b = i * n_cols + j, i * n_cols + (j + 1) % n_cols
            c, d = a + n_cols, b + n_cols
            f += [[a, c, d], [a, d, b]]
    return np.array(f, int)


def lifting_surface(pf: Planform, code: str, x0=0.0, z0=0.0, incidence_deg=0.0, n_span=14, n_af=36,
                    vertical=False, name="wing", kind="wing", both_sides=True) -> Mesh:
    """Поверхность крыла/оперения по планформе (заданной для одной консоли с корнем в y=0).
    Возвращает сетку с атрибутами meta: eta (по размаху), xc (доля хорды), upper (верх/низ)."""
    xa, za = naca4(code, n_af)
    npts = len(xa)
    ys = pf.semi * (1 - np.cos(np.linspace(0, math.pi / 2, n_span)))      # сгущение к концу
    V, eta, xc, up = [], [], [], []
    for y in ys:
        c = pf.chord(y)
        tw = -(pf.twist(y) + math.radians(incidence_deg))
        xs, zs = (xa - 0.25) * c, za * c
        xr = xs * math.cos(tw) - zs * math.sin(tw)
        zr = xs * math.sin(tw) + zs * math.cos(tw)
        x = x0 + (pf.x_le(y) - pf.x_le_root) + 0.25 * c + xr
        z = zr + y * math.tan(pf.dihedral)
        for k in range(npts):
            V.append([x[k], y, z0 + z[k]])
        eta += [y / pf.semi] * npts
        xc += list(xa)
        up += [k >= npts // 2 for k in range(npts)]
    V = np.array(V)
    F = _grid_faces(len(ys), npts)
    # торцевая заглушка на конце
    tip0 = (len(ys) - 1) * npts
    cidx = len(V)
    V = np.vstack([V, V[tip0:tip0 + npts - 1].mean(0)])
    eta.append(1.0)
    xc.append(0.5)
    up.append(True)
    F = np.vstack([F, [[tip0 + k, cidx, tip0 + k + 1] for k in range(npts - 1)]])
    m = Mesh(V, F, name, kind, {"eta": np.array(eta), "xc": np.array(xc), "upper": np.array(up),
                                "code": code, "pf": pf, "x0": x0, "z0": z0})
    upf = np.array(up)[m.faces].all(1)                 # нормали наружу: у граней верхней поверхности n_z > 0
    if upf.any() and m.face_normals()[upf, 2].mean() < 0:
        m.faces = m.faces[:, ::-1].copy()
    if vertical:                                     # y → z (киль)
        v = m.vertices.copy()
        v[:, 1], v[:, 2] = -(v[:, 2] - z0), v[:, 1] + z0
        return m.copy(vertices=v, faces=m.faces[:, ::-1].copy())
    if both_sides:
        left = m.mirrored_y()
        n0 = len(m.vertices)
        m = Mesh(np.vstack([m.vertices, left.vertices]), np.vstack([m.faces, left.faces + n0]), name, kind,
                 {k: (np.concatenate([v_, v_]) if isinstance(v_, np.ndarray) else v_) for k, v_ in m.meta.items()})
        m.meta["side"] = np.r_[np.ones(n0), -np.ones(n0)]
    return m


def body_of_revolution(x0: float, radii_fn, length: float, n_x=40, n_phi=28, z0=0.0, y0=0.0,
                       name="fuselage", kind="body") -> Mesh:
    xs = x0 + length * 0.5 * (1 - np.cos(np.linspace(0, math.pi, n_x)))
    phi = np.linspace(0, 2 * math.pi, n_phi, endpoint=False)
    V = [[x0, y0, z0]]
    for x in xs[1:-1]:
        r = max(radii_fn((x - x0) / length), 1e-4)
        V += [[x, y0 + r * math.sin(p), z0 + r * math.cos(p)] for p in phi]
    V.append([x0 + length, y0, z0])
    V = np.array(V)
    rings = len(xs) - 2
    F = [[0, 1 + (j + 1) % n_phi, 1 + j] for j in range(n_phi)]
    for i in range(rings - 1):
        for j in range(n_phi):
            a, b = 1 + i * n_phi + j, 1 + i * n_phi + (j + 1) % n_phi
            c, d = a + n_phi, b + n_phi
            F += [[a, b, d], [a, d, c]]
    last = len(V) - 1
    base = 1 + (rings - 1) * n_phi
    F += [[base + j, base + (j + 1) % n_phi, last] for j in range(n_phi)]
    return Mesh(V, np.array(F, int), name, kind).oriented_outward()


def fuselage_radius(f, fighter: bool):
    """Безразмерный профиль радиуса фюзеляжа r(ξ), ξ = x/L."""
    R = f.diameter / 2
    l_nose = min(2.2 * f.diameter / f.length, 0.35) if not fighter else min(3.2 * f.diameter / f.length, 0.4)
    l_tail = min(3.0 * f.diameter / f.length, 0.4)
    r_end = 0.15 if not fighter else 0.55          # у истребителя — срез сопла

    def r(xi):
        return r0(xi) * (math.sqrt(max(1 - ((xi - 0.96) / 0.04) ** 2, 0.0)) if xi > 0.96 else 1.0)

    def r0(xi):
        if xi < l_nose:
            t = xi / l_nose
            return R * (1 - (1 - t) ** 2) ** 0.5 if not fighter else R * math.sin(0.5 * math.pi * t) ** 0.8
        if xi > 1 - l_tail:
            t = (xi - (1 - l_tail)) / l_tail
            return R * (1 - (1 - r_end) * t**1.5)
        return R
    return r


def tail_planform(t, taper=0.45) -> Planform:
    span = math.sqrt(t.area * t.aspect_ratio)
    return Planform(t.area, span, taper, t.sweep_c4_deg)


def aircraft_meshes(ac, aero=None, detail: int = 1) -> list[Mesh]:
    """Поверхность самолёта по параметрическим исходным данным."""
    pf = aero.pf if aero is not None else Planform.from_wing(ac.wing)
    f = ac.fuselage
    fighter = ac.operations.certification == "MIL"
    R = f.diameter / 2
    z_wing = -0.15 * f.diameter if not fighter else 0.0
    ns, na = (14, 36) if detail <= 1 else (22, 60)
    out = [lifting_surface(pf, ac.wing.airfoil, pf.x_le_root, z_wing, ac.wing.incidence_deg, ns, na,
                           name="Крыло", kind="wing")]
    x_ac = pf.x_ac
    tail_code = f"00{max(int(round(100 * ac.htail.thickness_ratio)), 4):02d}"
    v_code = f"00{max(int(round(100 * ac.vtail.thickness_ratio)), 4):02d}"
    if f.tail_type == "twin_boom":
        out += _twin_boom_meshes(ac, pf, z_wing, tail_code, v_code, ns, na)
        out.append(body_of_revolution(0.0, fuselage_radius(f, fighter), f.length, 34 * detail, 26,
                                      name="Фюзеляж", kind="body"))
        out += _nacelle_meshes(ac, pf, z_wing, f, R, None)
        return out
    hpf = tail_planform(ac.htail)
    vpf = tail_planform(ac.vtail, 0.35)
    vpf.semi = vpf.b               # киль — одна «консоль» на полный размах
    vpf.tan_le = vpf.tan_c4 + (vpf.cr - vpf.ct) / (4 * vpf.semi) * 2 * 0.5
    vpf.x_le_root = 0.0
    xv = x_ac + ac.vtail.arm - (0.25 * vpf.cr + vpf.semi * 0.45 * vpf.tan_le)
    xv = min(xv, ac.fuselage.length - vpf.cr * 0.95)
    zv = R * 0.6
    out.append(lifting_surface(vpf, v_code, xv, zv, 0.0, max(ns // 2, 6), na, vertical=True,
                               name="Киль", kind="vtail", both_sides=False))
    hpf.x_le_root = 0.0
    xh = x_ac + ac.htail.arm - (0.25 * hpf.cr + hpf.semi * 0.42 * hpf.tan_le)
    if f.tail_type == "T":
        zh = zv + vpf.b * 0.97
        xh = xv + vpf.b * vpf.tan_le + 0.1 * vpf.ct
    else:
        zh = 0.15 * f.diameter if not fighter else 0.0
    xh = min(xh, ac.fuselage.length - 0.6 * hpf.cr) if f.tail_type != "T" else xh
    out.append(lifting_surface(hpf, tail_code, xh, zh, 0.0, max(ns // 2, 6), na, name="ГО", kind="htail"))
    out.append(body_of_revolution(0.0, fuselage_radius(f, fighter), f.length, 34 * detail, 26,
                                  name="Фюзеляж", kind="body"))
    out += _nacelle_meshes(ac, pf, z_wing, f, R, xv)
    return out


def _twin_boom_meshes(ac, pf, z_wing, h_code, v_code, ns, na) -> list[Mesh]:
    from .tail_arm import layout
    lay = layout(ac, pf, z_wing)
    tb = ac.tail_booms
    rb = tb.diameter_m / 2
    out = []
    L = lay["boom_length"]
    nose = min(3 * rb / L, 0.15)

    def boom_r(xi):
        if xi < nose:
            return rb * math.sqrt(max(1 - (1 - xi / nose) ** 2, 0.0))
        if xi > 0.97:
            return rb * math.sqrt(max(1 - ((xi - 0.97) / 0.03) ** 2, 0.0))
        return rb
    for side, nm in ((1, "Балка (прав.)"), (-1, "Балка (лев.)")):
        out.append(body_of_revolution(lay["x_boom_start"], boom_r, L, 30, 14, z0=lay["z_boom"],
                                      y0=side * lay["y_boom"], name=nm, kind="boom"))
    hpf = lay["htail_pf"]
    out.append(lifting_surface(hpf, h_code, lay["x_htail_le"], lay["z_htail"], 0.0, max(ns // 2, 6), na,
                               name="ГО", kind="htail"))
    vpf = lay["fin_pf"]
    for y in lay["fins_y"]:
        m = lifting_surface(vpf, v_code, lay["x_fin_le"], lay["z_fin"], 0.0, max(ns // 2, 6), na,
                            vertical=True, name="Киль" if len(lay["fins_y"]) == 1 else
                            f"Киль ({'прав.' if y > 0 else 'лев.'})", kind="vtail", both_sides=False)
        m.vertices[:, 1] += y
        out.append(m)
    return out


def _nacelle_meshes(ac, pf, z_wing, f, R, xv) -> list[Mesh]:
    out = []
    n = ac.nacelles
    if n.count > 0 and n.length > 0 and n.diameter > 0:
        rn = n.diameter / 2

        def nac_r(xi):
            if xi < 0.2:                                   # закруглённая обечайка воздухозаборника
                return rn * math.sqrt(max(1 - (1 - xi / 0.2) ** 2, 0.0))
            return rn if xi < 0.75 else rn * (1 - 0.4 * (xi - 0.75) / 0.25)
        rear = ac.propulsion.type in ("turbofan", "afterburning") and f.tail_type == "T" and xv is not None
        if rear:
            pos = [(xv - 0.4 * n.length, s * (R + rn * 1.25), R * 0.35) for s in (1, -1)][:n.count]
        else:
            ys = [0.33 * pf.semi * s for s in (1, -1)] if n.count >= 2 else [0.0]
            pos = [(pf.x_le(y) - 0.45 * n.length, y, z_wing - rn * 1.1) for y in ys]
        for i, (x, y, z) in enumerate(pos):
            m = body_of_revolution(x, nac_r, n.length, 18, 18, z0=z, y0=y, name=f"Гондола {i + 1}", kind="nacelle")
            out.append(m)
    return out


def components_meshes(ac) -> list[Mesh]:
    """Пользовательские 3D-модели из блока components (STL/OBJ: file или base64 data)."""
    res = []
    base = getattr(ac, "_base_dir", None)
    for c in ac.components:
        if c.data:
            m = load_mesh_base64(c.data, c.format or "stl", c.name, c.units)
        elif c.file:
            p = Path(c.file)
            if not p.is_absolute():
                p = Path(base or ".") / p
            m = load_mesh(p, c.format or None, c.name, c.units)
        else:
            raise ValueError(f"components[{c.name}]: задайте file или data")
        m = m.transformed(c.scale, c.rotation_deg, c.position)
        m.name, m.kind = c.name, c.kind
        m.meta["component"] = c
        res.append(m)
        if c.mirror_y:
            mm = m.mirrored_y()
            mm.name = f"{c.name} (лев.)"
            res.append(mm)
    return res
