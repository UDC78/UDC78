"""3D-обтекание самолёта для визуализации и анализа давления.

* Несущие поверхности (крыло + ГО) — совместная вихревая решётка: подковообразные вихри,
  сбегающие вдоль набегающего потока, полный закон Био–Савара (учёт скоса потока от крыла на ГО).
* Давление на крыле и оперении — «полосовая» схема: местный cl полосы из вихревой решётки →
  2D-панельный метод (Хесс–Смит) при эквивалентном угле атаки, теория скольжения (cos²Λ),
  поправка Кармана–Цзяня по нормальной к кромке составляющей числа Маха.
* Фюзеляж, гондолы, подвесные элементы и импортированные 3D-модели — 3D-панельный метод
  источников постоянной интенсивности на треугольных панелях (Hess & Smith 1967) с учётом
  поля скоростей, индуцированного крылом (интерференция), поправка Прандтля–Глауэрта.
* Линии тока — интегрирование (RK4) поля V∞ + вихри + источники; вихревое ядро Ламба
  сглаживает концевые вихри.

Связанная СК: x — назад, y — вправо, z — вверх; V∞ = (cos α, 0, sin α), |V∞| = 1.
"""
from __future__ import annotations

import math

import numpy as np

from .atmosphere import isa
from .geometry import Planform, naca4_camber
from .mesh import Mesh, aircraft_meshes, components_meshes
from .panel2d import airfoil_basis, alpha_for_cl, karman_tsien

FOUR_PI = 4 * math.pi


# ------------------------------------------------------------------ вихри
def segments_velocity(P, A, B, G, core=0.0):
    """Σ_k G_k · v(отрезок A_k→B_k) в точках P; core — радиус вихревого ядра, м."""
    P = np.atleast_2d(P)
    out = np.zeros_like(P, dtype=float)
    step = max(1, 200000 // max(len(A), 1))
    for i in range(0, len(P), step):
        p = P[i:i + step]
        r1 = p[:, None, :] - A[None]
        r2 = p[:, None, :] - B[None]
        r0 = (B - A)[None]
        cr = np.cross(r1, r2)
        cr2 = (cr**2).sum(-1)
        n1 = np.linalg.norm(r1, axis=-1)
        n2 = np.linalg.norm(r2, axis=-1)
        dot = (r0 * (r1 / np.maximum(n1, 1e-12)[..., None] - r2 / np.maximum(n2, 1e-12)[..., None])).sum(-1)
        l2 = (r0**2).sum(-1)
        den = cr2 + core**2 * l2
        k = np.where(den > 1e-14 * l2, dot / (FOUR_PI * np.maximum(den, 1e-300)), 0.0)
        out[i:i + step] = ((cr * k[..., None]) * G[None, :, None]).sum(1)
    return out


class Lattice:
    """Совместная вихревая решётка нескольких несущих поверхностей."""

    def __init__(self):
        self.A, self.B, self.CP, self.N, self.tau = [], [], [], [], []
        self.surfaces = []

    def add(self, name, pf: Planform, code: str, x0: float, z0: float, incidence_deg: float,
            n_span=24, n_chord=4):
        ns = 2 * (n_span // 2)
        th = np.linspace(0, math.pi, ns + 1)
        ye = -np.cos(th) * pf.semi
        yc = -np.cos(0.5 * (th[:-1] + th[1:])) * pf.semi
        dx_le = x0 - pf.x_le_root
        start = len(self.A)
        for j in range(ns):
            ya, yb, ym = ye[j], ye[j + 1], yc[j]
            ca, cb, cm = pf.chord(ya), pf.chord(yb), pf.chord(ym)
            for i in range(n_chord):
                f0 = i / n_chord
                fv, fc = f0 + 0.25 / n_chord, f0 + 0.75 / n_chord
                self.A.append([pf.x_le(ya) + dx_le + fv * ca, ya, z0])
                self.B.append([pf.x_le(yb) + dx_le + fv * cb, yb, z0])
                self.CP.append([pf.x_le(ym) + dx_le + fc * cm, ym, z0])
                _, dz = naca4_camber(code, np.array([fc]))
                tau = math.radians(incidence_deg) + float(pf.twist(ym)) - math.atan(float(dz[0]))
                self.tau.append(tau)
                self.N.append([math.sin(tau), 0.0, math.cos(tau)])
        self.surfaces.append({"name": name, "pf": pf, "code": code, "slice": slice(start, len(self.A)),
                              "ns": ns, "nc": n_chord, "y": yc, "dy": np.diff(ye), "chord": pf.chord(yc),
                              "x0": x0, "z0": z0, "incidence": incidence_deg})

    def build(self, ref_len: float):
        self.A, self.B, self.CP, self.N = map(np.array, (self.A, self.B, self.CP, self.N))
        self.far = 40 * ref_len

    def legs(self, alpha):
        d = np.array([math.cos(alpha), 0.0, math.sin(alpha)])
        Af, Bf = self.A + self.far * d, self.B + self.far * d
        # подкова: Af→A, A→B, B→Bf
        return (np.vstack([Af, self.A, self.B]), np.vstack([self.A, self.B, Bf]))

    def solve(self, alpha):
        """Граничные условия — с плоским следом (линейная теория, матрица не зависит от α);
        для расчёта поля скоростей следы направляются по набегающему потоку."""
        n = len(self.A)
        if not hasattr(self, "_inv"):
            SA, SB = self.legs(0.0)
            M = np.zeros((n, n))
            for j in range(n):
                cols = np.array([j, j + n, j + 2 * n])
                M[:, j] = (segments_velocity(self.CP, SA[cols], SB[cols], np.ones(3)) * self.N).sum(1)
            self._inv = np.linalg.inv(M)
        vinf = np.array([math.cos(alpha), 0.0, math.sin(alpha)])
        G = self._inv @ (-(self.N @ vinf))
        self.G = G
        self.segA, self.segB = self.legs(alpha)
        self.segG = np.concatenate([G, G, G])
        return G

    def strips(self, G, S_ref):
        out = {}
        for s in self.surfaces:
            g = G[s["slice"]].reshape(s["ns"], s["nc"]).sum(1)
            cl = 2 * g / s["chord"]
            out[s["name"]] = {"y": s["y"], "cl": cl, "CL_ref": float(2 * (g * s["dy"]).sum() / S_ref)}
        return out

    def velocity(self, P, core=0.0):
        return segments_velocity(P, self.segA, self.segB, self.segG, core)


# ------------------------------------------------------------------ источники (3D панели)
def _subtri(tri, level=2):
    """Разбиение треугольников (m,3,3) на 4^level подтреугольников: центроиды и площади."""
    t = tri
    for _ in range(level):
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        t = np.concatenate([np.stack(x, 1) for x in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    m = len(tri)
    k = len(t) // m
    cen = t.mean(1).reshape(k, m, 3).transpose(1, 0, 2)
    ar = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).reshape(k, m).T
    return cen, ar


class SourcePanels:
    def __init__(self, meshes: list[Mesh]):
        self.meshes = meshes
        self.tri = np.concatenate([m.tri for m in meshes])
        self.c = self.tri.mean(1)
        nrm = np.cross(self.tri[:, 1] - self.tri[:, 0], self.tri[:, 2] - self.tri[:, 0])
        self.area = 0.5 * np.linalg.norm(nrm, axis=1)
        self.n = nrm / np.maximum(2 * self.area, 1e-300)[:, None]
        self.size = np.sqrt(np.maximum(self.area, 1e-300))
        self.qc, self.qa = _subtri(self.tri, 2)
        self.owner = np.concatenate([np.full(len(m.faces), i) for i, m in enumerate(meshes)])
        self.sigma = np.zeros(len(self.c))

    def _matrix(self, P, near_factor=3.0, exclude_self=False):
        """Матрица скоростей (len(P), N, 3) от единичных источников (интенсивность на ед. площади)."""
        d = P[:, None, :] - self.c[None]
        r = np.linalg.norm(d, axis=-1)
        V = d * (self.area / (FOUR_PI * np.maximum(r, 1e-12) ** 3))[..., None]
        near = r < near_factor * self.size[None]
        if exclude_self:
            near[np.arange(len(P)), np.arange(len(P))] = False
        ii, jj = np.nonzero(near)
        if len(ii):
            dq = P[ii][:, None, :] - self.qc[jj]
            rq = np.linalg.norm(dq, axis=-1)
            V[ii, jj] = (dq * (self.qa[jj] / (FOUR_PI * np.maximum(rq, 1e-9) ** 3))[..., None]).sum(1)
        if exclude_self:
            idx = np.arange(len(P))
            V[idx, idx] = 0.5 * self.n           # σ/2 по нормали — собственная панель
        return V

    def solve(self, vext):
        """vext — внешняя скорость в центроидах (V∞ + индуцированная вихрями)."""
        N = len(self.c)
        A = np.zeros((N, N))
        for i0 in range(0, N, 400):
            sl = slice(i0, min(i0 + 400, N))
            idx = np.arange(i0, min(i0 + 400, N))
            M = self._matrix(self.c[sl], exclude_self=False)
            M[np.arange(len(idx)), idx] = 0.5 * self.n[idx]
            A[sl] = (M * self.n[sl][:, None, :]).sum(-1)
        self.sigma = np.linalg.solve(A, -(vext * self.n).sum(1))
        if hasattr(self, "_lump"):
            del self._lump
        Vs = np.zeros((N, 3))
        for i0 in range(0, N, 400):
            sl = slice(i0, min(i0 + 400, N))
            idx = np.arange(i0, min(i0 + 400, N))
            M = self._matrix(self.c[sl])
            M[np.arange(len(idx)), idx] = 0.0
            Vs[sl] = np.einsum("pjk,j->pk", M, self.sigma)
        V = vext + Vs + 0.5 * self.sigma[:, None] * self.n
        Vt = V - (V * self.n).sum(1)[:, None] * self.n          # касательная составляющая
        return Vt

    def lumped(self, n_max=700):
        """Укрупнение источников для расчёта поля (группировка по ячейкам решётки)."""
        q = self.area * self.sigma
        if len(q) <= n_max:
            self._lump = (self.c, q, 0.5 * self.size)
            return
        lo, hi = self.c.min(0), self.c.max(0)
        cell = (np.prod(np.maximum(hi - lo, 1e-6)) / n_max) ** (1 / 3)
        for _ in range(20):
            key = np.floor((self.c - lo) / cell).astype(np.int64)
            _, inv = np.unique(key, axis=0, return_inverse=True)
            inv = inv.reshape(-1)
            if inv.max() + 1 <= n_max:
                break
            cell *= 1.2
        k = inv.max() + 1
        w = np.bincount(inv, self.area, k)
        pos = np.stack([np.bincount(inv, self.area * self.c[:, j], k) for j in range(3)], 1) / w[:, None]
        self._lump = (pos, np.bincount(inv, q, k), 0.6 * cell * np.ones(k))

    def velocity(self, P):
        if not hasattr(self, "_lump"):
            self.lumped()
        c, q, core = self._lump
        d = P[:, None, :] - c[None]
        r = np.linalg.norm(d, axis=-1)
        rr = np.maximum(r, core[None])
        return (d * (q / (FOUR_PI * rr**3))[..., None]).sum(1)


# ------------------------------------------------------------------ сборка задачи
def _face_to_vertex(mesh: Mesh, face_vals):
    acc = np.zeros(len(mesh.vertices))
    w = np.zeros(len(mesh.vertices))
    a = mesh.face_areas()
    for k in range(3):
        np.add.at(acc, mesh.faces[:, k], face_vals * a)
        np.add.at(w, mesh.faces[:, k], a)
    return acc / np.maximum(w, 1e-300)


def _nearest(src_pts, dst_pts, chunk=2000):
    out = np.zeros(len(dst_pts), int)
    for i in range(0, len(dst_pts), chunk):
        d = ((dst_pts[i:i + chunk, None, :] - src_pts[None]) ** 2).sum(-1)
        out[i:i + chunk] = d.argmin(1)
    return out


class FlowModel:
    """Модель обтекания самолёта (с импортированными элементами)."""

    def __init__(self, ac, aero=None, mach: float | None = None, body_panels: int = 3200):
        from .aerodynamics import Aerodynamics
        self.ac = ac
        self.aero = aero or Aerodynamics(ac)
        op = ac.operations
        m_cr = op.cruise_mach if op.cruise_mach > 0 else op.cruise_tas_kt * 0.514444 / isa(op.cruise_altitude_m).a
        self.mach_req = m_cr if mach is None else mach
        self.mach = min(self.mach_req, 0.85)
        self.meshes = aircraft_meshes(ac, self.aero)
        self.warnings = []
        if self.mach_req > 0.85:
            self.warnings.append(f"M = {self.mach_req:.2f}: модель дозвуковая, давление показано для M = 0.85")
        try:
            self.meshes += components_meshes(ac)
        except (OSError, ValueError) as e:
            self.warnings.append(f"3D-модели не загружены: {e}")
        pf = self.aero.pf
        self.ref = {"S": pf.S, "b": pf.b, "mac": pf.mac, "L": ac.fuselage.length}
        wing = next(m for m in self.meshes if m.kind == "wing")
        ht = next(m for m in self.meshes if m.kind == "htail")
        self.lat = Lattice()
        z_w = _plane_z(wing)
        self.lat.add("wing", pf, ac.wing.airfoil, pf.x_le_root, z_w, ac.wing.incidence_deg, 28, 4)
        hpf = ht.meta["pf"]
        x_h = float(ht.meta["x0"])
        hcode = _code_from(ht)
        hpf.x_le_root = 0.0
        self.lat.add("htail", hpf, hcode, x_h, _plane_z(ht), 0.0, 14, 3)
        self.lat.build(max(pf.b, ac.fuselage.length))
        # тела для панельного метода
        self.body_idx = [i for i, m in enumerate(self.meshes)
                         if m.kind in ("body", "nacelle", "boom") or (m.kind == "store" and _flow_flag(m))]
        total = sum(len(self.meshes[i].faces) for i in self.body_idx) or 1
        self.coarse = []
        for i in self.body_idx:
            m = self.meshes[i]
            budget = max(int(body_panels * len(m.faces) / total), 200)
            self.coarse.append(m if len(m.faces) <= budget else m.decimated(budget))
        self.src = SourcePanels(self.coarse) if self.coarse else None
        self.basis = {}

    # ---------------------------------------------------------------- давление на несущих поверхностях
    def _surface_cp(self, mesh: Mesh, eta_cl, sweep: float):
        code = _code_from(mesh)
        if code not in self.basis:
            self.basis[code] = airfoil_basis(code, 160)
        b = self.basis[code]
        eta = np.abs(mesh.meta["eta"])
        cl = np.interp(eta, *eta_cl)
        c2 = math.cos(sweep) ** 2
        al = alpha_for_cl(b, cl / c2)
        up = mesh.meta["upper"]
        xc = np.clip(mesh.meta["xc"], 0, 1)
        res = np.zeros(len(eta))
        for mask, sel in ((up, b["upper"]), (~up, ~b["upper"])):
            x = b["xc"][sel]
            order = np.argsort(x)
            v0 = np.interp(xc[mask], x[order], b["vt0"][sel][order])
            v90 = np.interp(xc[mask], x[order], b["vt90"][sel][order])
            vt = np.cos(al[mask]) * v0 + np.sin(al[mask]) * v90
            res[mask] = 1 - vt**2
        mn = self.mach * math.cos(sweep)
        cp = karman_tsien(np.maximum(res, _kt_floor(mn)), mn) * c2
        return _limit_cp(cp, self.mach)

    def solve(self, alpha_deg: float, streamlines: bool = True, n_lines: int = 70, bodies: bool = True) -> dict:
        a = math.radians(alpha_deg)
        G = self.lat.solve(a)
        S = self.ref["S"]
        strips = self.lat.strips(G, S)
        surf = []
        for m in self.meshes:
            if m.kind in ("wing", "htail", "vtail"):
                if m.kind == "vtail":
                    eta_cl = (np.array([0.0, 1.0]), np.zeros(2))
                    sweep = math.radians(self.ac.vtail.sweep_c4_deg)
                else:
                    st = strips["wing" if m.kind == "wing" else "htail"]
                    pf = self.aero.pf if m.kind == "wing" else m.meta["pf"]
                    half = st["y"] >= 0
                    eta_cl = (st["y"][half] / pf.semi, st["cl"][half])
                    sweep = pf.sweep(0.25)
                cp = self._surface_cp(m, eta_cl, sweep)
                surf.append({"name": m.name, "kind": m.kind, "cp": cp})
        vinf = np.array([math.cos(a), 0.0, math.sin(a)])
        if self.src is not None and bodies:
            # ядро вихря ~0.25 САХ: несущие вихри проходят сквозь фюзеляж (центроплан)
            vext = vinf + self.lat.velocity(self.src.c, core=0.25 * self.ref["mac"])
            Vt = self.src.solve(vext)
            cpf = _limit_cp(karman_tsien(np.maximum(1 - (Vt**2).sum(1), _kt_floor(self.mach)), self.mach),
                            self.mach)
            off = 0
            for k, i in enumerate(self.body_idx):
                m, mc = self.meshes[i], self.coarse[k]
                cpc = cpf[off:off + len(mc.faces)]
                off += len(mc.faces)
                if mc is m:
                    cpv = _face_to_vertex(m, cpc)
                else:
                    cpv = cpc[_nearest(mc.centroids(), m.vertices)]
                surf.append({"name": m.name, "kind": m.kind, "cp": cpv})
        for m in self.meshes:
            if not any(s["name"] == m.name for s in surf):
                surf.append({"name": m.name, "kind": m.kind, "cp": None})
        CL = sum(v["CL_ref"] for v in strips.values())
        cps = _cp_star(self.mach)
        sup = {}
        for srf in surf:
            if srf["cp"] is not None and srf["kind"] in ("wing", "htail"):
                sup[srf["name"]] = float(np.mean(np.asarray(srf["cp"]) < cps))
        res = {"alpha_deg": alpha_deg, "mach": self.mach, "CL_lattice": CL, "cp_star": cps,
               "supersonic_fraction": sup,
               "CL_wing": strips["wing"]["CL_ref"], "CL_htail": strips["htail"]["CL_ref"],
               "strips": {k: {"y": v["y"].tolist(), "cl": v["cl"].tolist()} for k, v in strips.items()},
               "surfaces": surf}
        if streamlines:
            res["streamlines"] = self.streamlines(a, n_lines)
        return res

    # ---------------------------------------------------------------- сечения поля течения («CFD-срезы»)
    def slices(self, alpha_deg: float, strips: dict, etas=(0.15, 0.45, 0.75, 0.92), nx=89, nz=45,
               n_cross=(81, 41)) -> dict:
        """Поле течения в плоскостях для визуализации (вызывать сразу после solve(alpha_deg)).

        * Продольные сечения крыла: 2D панельный метод (с толщиной профиля) при местном cl полосы — Cp и V/V∞.
        * Поперечные плоскости за крылом и за оперением: скос потока (w) и поперечная скорость — концевые вихри
          (вихревая решётка + источники тел)."""
        from .panel2d import flow_field
        a = math.radians(alpha_deg)
        pf = self.aero.pf
        code = self.ac.wing.airfoil
        b = self.basis.get(code) or airfoil_basis(code)
        self.basis[code] = b
        wing = next(m for m in self.meshes if m.kind == "wing")
        zw = _plane_z(wing)
        st = strips["wing"]
        ys, cls = np.asarray(st["y"]), np.asarray(st["cl"])
        h = ys >= 0
        X, Z = np.meshgrid(np.linspace(-0.5, 1.7, nx), np.linspace(-0.55, 0.55, nz))
        sections = []
        for eta in etas:
            y = eta * pf.semi
            cl = float(np.interp(y, ys[h], cls[h]))
            a2 = math.degrees(float(alpha_for_cl(b, cl)))
            U, V, CP, _ = flow_field(code, a2, X, Z)
            sp = np.hypot(U, V)
            # плоскость сечения в осях самолёта (хорда вдоль x), поток — под местным углом a2 к хорде
            sections.append({"eta": eta, "y": y, "chord": float(pf.chord(y)), "x_le": float(pf.x_le(y)),
                             "z": zw + y * math.tan(pf.dihedral), "cl": cl, "alpha_local_deg": a2,
                             "nx": nx, "nz": nz, "x0": -0.5, "x1": 1.7, "z0": -0.55, "z1": 0.55,
                             "cp": np.nan_to_num(CP, nan=-99.0).astype(np.float32),
                             "speed": np.nan_to_num(sp, nan=-99.0).astype(np.float32)})
        cross = []
        allv = np.vstack([m.vertices for m in self.meshes])
        x_wte = pf.x_le_root + pf.cr + 0.15 * pf.mac
        x_tail = allv[:, 0].max() + 0.3 * pf.mac
        ny, nzc = n_cross
        yy = np.linspace(-0.7 * pf.b, 0.7 * pf.b, ny)
        zz = zw + np.linspace(-0.28 * pf.b, 0.28 * pf.b, nzc)
        Yg, Zg = np.meshgrid(yy, zz)
        for name, xp in (("за крылом", x_wte), ("за оперением", x_tail)):
            P = np.column_stack([np.full(Yg.size, xp), Yg.ravel(), Zg.ravel()])
            v = self.velocity(P, a, core=0.04 * pf.mac)
            # возмущения относительно набегающего потока (в осях потока: вниз — скос)
            vy = v[:, 1]
            wz = v[:, 2] - math.sin(a)
            cross.append({"name": name, "x": float(xp), "ny": ny, "nz": nzc, "y0": float(yy[0]), "y1": float(yy[-1]),
                          "z0": float(zz[0]), "z1": float(zz[-1]),
                          "vy": vy.astype(np.float32), "vz": wz.astype(np.float32)})
        return {"sections": sections, "cross": cross}

    # ---------------------------------------------------------------- поле скоростей и линии тока
    def velocity(self, P, alpha, core=None):
        core = 0.06 * self.ref["mac"] if core is None else core
        v = np.array([math.cos(alpha), 0.0, math.sin(alpha)]) + self.lat.velocity(P, core)
        if self.src is not None:
            v = v + self.src.velocity(P)
        return v

    def seeds(self, alpha, n_lines=70):
        """Затравки линий тока: точки-«цели» у передних кромок и носа, отнесённые вверх по потоку."""
        b, L, mac = self.ref["b"], self.ref["L"], self.ref["mac"]
        pf = self.aero.pf
        wing = next(m for m in self.meshes if m.kind == "wing")
        zw = _plane_z(wing)
        x0 = -0.15 * L
        tg = []
        n_rake = max(n_lines // 5, 5)
        for y in np.linspace(-0.62 * b, 0.62 * b, n_rake):
            xt = float(pf.x_le(min(abs(y), pf.semi)))
            tg += [[xt, y, zw + 0.12 * mac], [xt, y, zw - 0.12 * mac]]
        for sgn in (1, -1):
            for f in (0.9, 0.97, 1.03, 1.1):
                xt = float(pf.x_le(pf.semi))
                for zz in (0.03, -0.03, 0.25):
                    tg.append([xt, sgn * f * pf.semi, zw + zz * mac])
        R = self.ac.fuselage.diameter / 2
        for ph in np.linspace(0, 2 * math.pi, 8, endpoint=False):
            tg.append([0.0, 0.8 * R * math.sin(ph), 0.8 * R * math.cos(ph)])
        T = np.array(tg, float)
        P = T.copy()
        P[:, 0] = x0
        P[:, 2] = T[:, 2] - (T[:, 0] - x0) * math.tan(alpha)
        return P

    def streamlines(self, alpha, n_lines=70, steps=300):
        """Линии тока (метод средней точки, шаг по длине дуги)."""
        P = self.seeds(alpha, n_lines)
        allv = np.vstack([m.vertices for m in self.meshes])
        x_end = allv[:, 0].max() + 0.9 * self.ref["b"]
        h = (x_end - P[:, 0].min()) / 220
        X = P.copy()
        alive = np.ones(len(P), bool)
        paths, speeds = [], []
        for _ in range(steps):
            v1 = self.velocity(X, alpha)
            sp = np.linalg.norm(v1, axis=1)
            paths.append(X.copy())
            speeds.append(sp)
            if not alive.any():
                break
            k1 = v1 / np.maximum(sp, 1e-9)[:, None]
            v2 = self.velocity(X + 0.5 * h * k1, alpha)
            k2 = v2 / np.maximum(np.linalg.norm(v2, axis=1), 1e-9)[:, None]
            Xn = X + h * k2
            X = np.where(alive[:, None], Xn, X)
            alive &= X[:, 0] < x_end
        paths = np.stack(paths, 1)
        speeds = np.stack(speeds, 1)
        out = []
        for i in range(len(P)):
            p = paths[i]
            d = np.linalg.norm(np.diff(p, axis=0), axis=1)
            keep = np.r_[True, d > 1e-9]
            out.append({"points": np.round(p[keep], 4).tolist(), "speed": np.round(speeds[i][keep], 4).tolist()})
        return out


def _plane_z(mesh: Mesh) -> float:
    """Высота плоскости несущей поверхности у корня."""
    eta = np.abs(mesh.meta["eta"])
    root = eta < 1e-6
    return float(mesh.vertices[root, 2].mean()) if root.any() else float(mesh.vertices[:, 2].mean())


def _code_from(mesh: Mesh) -> str:
    return mesh.meta.get("code", "0012")


def _flow_flag(m: Mesh) -> bool:
    c = m.meta.get("component")
    return bool(c is None or c.flow)


def _cp_star(m: float) -> float:
    """Критический Cp (местная скорость звука)."""
    if m <= 0.05:
        return -1e9
    return 2 / (1.4 * m**2) * (((2 + 0.4 * m**2) / 2.4) ** 3.5 - 1)


def _kt_floor(m: float) -> float:
    """Нижняя граница Cp0, при которой формула Кармана–Цзяня ещё не вырождается."""
    if m <= 0.05:
        return -1e9
    b = math.sqrt(1 - min(m, 0.95) ** 2)
    return -0.9 * 2 * b * (1 + b) / m**2


def _limit_cp(cp, m: float):
    """Ограничение Cp: не выше полного торможения и не ниже вакуума."""
    if m <= 0.05:
        return np.minimum(cp, 1.0)
    cp_stag = 2 / (1.4 * m**2) * ((1 + 0.2 * m**2) ** 3.5 - 1)
    return np.clip(cp, -2 / (1.4 * m**2), cp_stag)


def flow_analysis(ac, aero=None, alphas=None, mach=None, streamlines=True, n_lines=70, slices=False) -> dict:
    """Расчёт обтекания для серии углов атаки. Возвращает геометрию и поля для визуализации."""
    fm = FlowModel(ac, aero, mach)
    if alphas is None:
        alphas = default_alphas(ac, fm)
    cases = []
    for a in alphas:
        c = fm.solve(float(a), streamlines, n_lines)
        if slices:
            c["slices"] = fm.slices(float(a), c["strips"])
        cases.append(c)
    return {"model": fm, "cases": cases, "warnings": fm.warnings}


def default_alphas(ac, fm: FlowModel):
    """Крейсерский угол атаки (по потребному CL) и угол, близкий к манёвренному/взлётному."""
    op, m = ac.operations, ac.mass
    at = isa(op.cruise_altitude_m)
    V = fm.mach_req * at.a if op.cruise_mach > 0 else op.cruise_tas_kt * 0.514444
    CL_req = (m.mtow - 0.4 * m.max_fuel) * 9.80665 / (0.5 * at.rho * V**2 * fm.ref["S"])
    c0 = fm.solve(0.0, False, bodies=False)["CL_lattice"]
    c1 = fm.solve(4.0, False, bodies=False)["CL_lattice"]
    a_cr = 4.0 * (CL_req - c0) / max(c1 - c0, 1e-6)
    a_cr = float(np.clip(a_cr, -2, 10))
    return [round(a_cr, 1), round(min(a_cr + 6.0, 14.0), 1)]


def flow_summary(ac, aero=None, alpha_deg=None, mach=None, field=True) -> dict:
    """Компактные результаты обтекания для отчёта: Cp по элементам, cl по размаху, грани для карты
    давления (вид сверху/снизу), поле скоростей у профиля."""
    from .panel2d import flow_field
    fm = FlowModel(ac, aero, mach)
    if alpha_deg is None:
        alpha_deg = default_alphas(ac, fm)[0]
    r = fm.solve(float(alpha_deg), streamlines=False)
    elems, faces = [], []
    for m in fm.meshes:
        srf = next(x for x in r["surfaces"] if x["name"] == m.name)
        cp = srf["cp"]
        if cp is None:
            continue
        cp = np.asarray(cp, float)
        elems.append({"name": m.name, "kind": m.kind, "cp_min": float(cp.min()), "cp_max": float(cp.max()),
                      "area_m2": m.area()})
        fc = cp[m.faces].mean(1)
        c = m.centroids()
        n = m.face_normals()
        tri = m.tri
        faces.append(np.column_stack([tri[:, :, 0], tri[:, :, 1], c[:, 2], n[:, 2], fc]))
    F = np.round(np.vstack(faces), 4) if faces else np.zeros((0, 9))
    out = {"alpha_deg": float(alpha_deg), "mach": fm.mach, "CL_lattice": r["CL_lattice"],
           "cp_star": r["cp_star"], "supersonic_fraction": r["supersonic_fraction"],
           "CL_wing": r["CL_wing"], "CL_htail": r["CL_htail"], "strips": r["strips"], "elements": elems,
           "faces": F.tolist(), "warnings": fm.warnings,
           "method": "вихревая решётка (крыло+ГО) + 2D панельный метод по полосам + 3D панели источников (тела)"}
    if field:
        code = ac.wing.airfoil
        b = fm.basis.get(code) or airfoil_basis(code)
        eta = np.array(r["strips"]["wing"]["y"]) / fm.aero.pf.semi
        cl_mac = float(np.interp(0.4, np.abs(eta), r["strips"]["wing"]["cl"]))
        a2 = math.degrees(float(alpha_for_cl(b, cl_mac)))
        X, Y = np.meshgrid(np.linspace(-0.6, 1.8, 121), np.linspace(-0.6, 0.6, 61))
        U, V, CP, (xn, yn) = flow_field(code, a2, X, Y)
        out["airfoil_field"] = {"code": code, "alpha_deg": a2, "cl": cl_mac, "x": X[0].tolist(),
                                "y": Y[:, 0].tolist(), "u": np.round(U, 4).tolist(), "v": np.round(V, 4).tolist(),
                                "cp": np.round(CP, 4).tolist(), "xn": xn.tolist(), "yn": yn.tolist()}
    return out
