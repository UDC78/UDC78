"""Профили крыла: NACA 4- и 5-значные (аналитически), база профилей (координаты UIUC, как на
airfoiltools.com) и собственные файлы .dat (форматы Selig и Lednicer).

Профиль задаётся строкой `wing.airfoil`:
  "2412", "NACA 2412"      — NACA 4-digit (аналитически, замкнутая задняя кромка);
  "23012", "NACA 23112"    — NACA 5-digit, в т. ч. с обратной кривизной (S-образная средняя линия);
  "clarky", "e387", "s1223", "naca64212" … — профиль из встроенной базы (≈2100 профилей UIUC);
  "профили/my.dat"         — свой файл координат (Selig или Lednicer).

Все профили приводятся к хорде 1 (носок в (0, 0), задняя кромка в (1, 0)); средняя линия и толщина
считаются по верхней и нижней поверхностям на одинаковых x.
"""
from __future__ import annotations

import gzip
import json
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

DB_FILE = Path(__file__).resolve().parent / "data" / "airfoils.json.gz"

# NACA 5-digit: P → (m, k1) для Cl расч = 0.3; с обратной кривизной — (m, k1, k2/k1)
_NACA5 = {1: (0.0580, 361.4), 2: (0.1260, 51.640), 3: (0.2025, 15.957), 4: (0.2900, 6.643), 5: (0.3910, 3.230)}
_NACA5R = {2: (0.1300, 51.990, 0.000764), 3: (0.2170, 15.793, 0.00677), 4: (0.3180, 6.520, 0.0303),
           5: (0.4410, 3.191, 0.1355)}


def _cos_x(n: int) -> np.ndarray:
    return 0.5 * (1 - np.cos(np.linspace(0.0, math.pi, n + 1)))


def _naca_thickness(t: float, x):
    return 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)


class Airfoil:
    """Профиль единичной хорды: верхняя и нижняя поверхности y(x) на общей сетке x (0…1)."""

    def __init__(self, name: str, title: str, source: str, x, yu, yl, camber_fn=None, raw=None):
        self.name, self.title, self.source = name, title, source
        self.raw = None if raw is None else np.asarray(raw, float)   # исходные точки Selig (нормированные)
        self.x = np.asarray(x, float)
        self.yu = np.asarray(yu, float)
        self.yl = np.asarray(yl, float)
        self._camber_fn = camber_fn                     # аналитическая средняя линия (NACA)

    # ------------------------------------------------------------------ построение
    @classmethod
    def from_points(cls, name: str, title: str, source: str, pts) -> "Airfoil":
        """Из точек контура (любой обход, любые масштаб и поворот хорды)."""
        p = np.asarray(pts, float)
        p = p[np.isfinite(p).all(1)]
        keep = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-9]
        p = p[keep]
        if len(p) < 8:
            raise ValueError(f"профиль {name}: мало точек ({len(p)})")
        te = 0.5 * (p[0] + p[-1])
        i_le = int(np.argmax(np.linalg.norm(p - te, axis=1)))          # носок — дальше всего от задней кромки
        le = p[i_le]
        ch = te - le
        c = float(np.hypot(*ch))
        ang = math.atan2(ch[1], ch[0])
        R = np.array([[math.cos(-ang), -math.sin(-ang)], [math.sin(-ang), math.cos(-ang)]])
        q = (p - le) @ R.T / c
        s1, s2 = q[: i_le + 1][::-1], q[i_le:]                         # от носка к задней кромке
        if np.trapezoid(s1[:, 1], s1[:, 0]) < np.trapezoid(s2[:, 1], s2[:, 0]):
            s1, s2 = s2, s1
        x = _cos_x(100)

        def interp(s):
            s = s[np.argsort(s[:, 0], kind="stable")]
            xs, idx = np.unique(np.clip(s[:, 0], 0, 1), return_index=True)
            return np.interp(x, xs, s[idx, 1])
        yu, yl = interp(s1), interp(s2)
        yu[0] = yl[0] = 0.5 * (yu[0] + yl[0])
        raw = np.vstack([s1[::-1], s2[1:]])                             # Selig: верх от задней кромки, низ
        return cls(name, title, source, x, yu, yl, raw=raw)

    @classmethod
    def naca4(cls, code: str) -> "Airfoil":
        m, p, t = int(code[0]) / 100, int(code[1]) / 10, int(code[2:]) / 100

        def camber(x):
            x = np.asarray(x, float)
            if m == 0 or p == 0:
                return np.zeros_like(x), np.zeros_like(x)
            zc = np.where(x < p, m / p ** 2 * (2 * p * x - x ** 2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x ** 2))
            dz = np.where(x < p, 2 * m / p ** 2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
            return zc, dz
        return cls._naca(f"NACA {code}", "NACA 4-digit", t, camber)

    @classmethod
    def naca5(cls, code: str) -> "Airfoil":
        L, P, Q, t = int(code[0]), int(code[1]), int(code[2]), int(code[3:]) / 100
        k_cl = L * 0.15 / 0.3
        if Q == 0:
            if P not in _NACA5:
                raise ValueError(f"NACA {code}: вторая цифра 1…5")
            m, k1 = _NACA5[P]

            def camber(x):
                x = np.asarray(x, float)
                zc = np.where(x < m, k1 / 6 * (x ** 3 - 3 * m * x ** 2 + m * m * (3 - m) * x), k1 * m ** 3 / 6 * (1 - x))
                dz = np.where(x < m, k1 / 6 * (3 * x ** 2 - 6 * m * x + m * m * (3 - m)), -k1 * m ** 3 / 6 * np.ones_like(x))
                return k_cl * zc, k_cl * dz
        else:
            if P not in _NACA5R:
                raise ValueError(f"NACA {code}: с обратной кривизной вторая цифра 2…5")
            m, k1, r = _NACA5R[P]

            def camber(x):
                x = np.asarray(x, float)
                a = k1 / 6 * ((x - m) ** 3 - r * (1 - m) ** 3 * x - m ** 3 * x + m ** 3)
                b = k1 / 6 * (r * (x - m) ** 3 - r * (1 - m) ** 3 * x - m ** 3 * x + m ** 3)
                da = k1 / 6 * (3 * (x - m) ** 2 - r * (1 - m) ** 3 - m ** 3)
                db = k1 / 6 * (3 * r * (x - m) ** 2 - r * (1 - m) ** 3 - m ** 3)
                return k_cl * np.where(x < m, a, b), k_cl * np.where(x < m, da, db)
        return cls._naca(f"NACA {code}", "NACA 5-digit" + (" (обратная кривизна)" if Q else ""), t, camber)

    @classmethod
    def _naca(cls, name, title, t, camber) -> "Airfoil":
        x = _cos_x(100)
        yt = _naca_thickness(t, x)
        zc, dz = camber(x)
        th = np.arctan(dz)
        xu, yu = x - yt * np.sin(th), zc + yt * np.cos(th)
        xl, yl = x + yt * np.sin(th), zc - yt * np.cos(th)
        a = cls(name, title, "naca", x, np.interp(x, xu, yu), np.interp(x, xl, yl), camber)
        a._t = t
        return a

    # ------------------------------------------------------------------ геометрия
    def camber(self, x):
        """Средняя линия z_c(x) и наклон dz/dx."""
        x = np.asarray(x, float)
        if self._camber_fn is not None:
            return self._camber_fn(x)
        zc = 0.5 * (self.yu + self.yl)
        dz = np.gradient(zc, self.x)
        return np.interp(x, self.x, zc), np.interp(x, self.x, dz)

    def thickness(self, x):
        return np.interp(np.asarray(x, float), self.x, self.yu - self.yl)

    def coords(self, n: int = 80):
        """Замкнутый контур (как naca4): задняя кромка → нижняя → носок → верхняя → задняя кромка; 2n+1 точек."""
        if self._camber_fn is not None:
            xc = _cos_x(n)
            yt = _naca_thickness(self._t, xc)
            zc, dz = self._camber_fn(xc)
            th = np.arctan(dz)
            xu, yu = xc - yt * np.sin(th), zc + yt * np.cos(th)
            xl, yl = xc + yt * np.sin(th), zc - yt * np.cos(th)
        else:
            xc = _cos_x(n)
            xu = xl = xc
            yu, yl = np.interp(xc, self.x, self.yu), np.interp(xc, self.x, self.yl)
        return np.concatenate([xl[::-1], xu[1:]]), np.concatenate([yl[::-1], yu[1:]])

    def selig(self, n: int = 80) -> np.ndarray:
        """Координаты в формате Selig: от задней кромки по верхней поверхности к носку и по нижней обратно."""
        x, y = self.coords(n)
        return np.column_stack([x[::-1], y[::-1]])

    def points(self) -> np.ndarray:
        """Исходные точки профиля (Selig, хорда 1) — для аппроксимации; у NACA — 201 точка по формулам."""
        return self.raw if self.raw is not None else self.selig(100)

    def dat_text(self, n: int = 80) -> str:
        pts = self.points() if self.raw is not None else self.selig(n)
        return f"{self.name}\n" + "\n".join(f"{a:.6f} {b:.6f}" for a, b in pts) + "\n"

    def properties(self) -> dict:
        t = self.yu - self.yl
        zc = 0.5 * (self.yu + self.yl)
        it, ic = int(np.argmax(t)), int(np.argmax(np.abs(zc)))
        return {"name": self.name, "title": self.title, "source": self.source,
                "thickness": float(t[it]), "x_thickness": float(self.x[it]),
                "camber": float(zc[ic]), "x_camber": float(self.x[ic]),
                "te_thickness": float(t[-1]), "le_radius": _le_radius(self)}


def _le_radius(a: Airfoil) -> float:
    """Радиус носка по окружности через носок и точки x = 0.005 сверху и снизу."""
    x0 = 0.005
    pu = np.array([x0, float(np.interp(x0, a.x, a.yu))])
    pl = np.array([x0, float(np.interp(x0, a.x, a.yl))])
    p0 = np.array([0.0, float(0.5 * (a.yu[0] + a.yl[0]))])
    A = 2 * np.array([pu - p0, pl - p0])
    b = np.array([pu @ pu - p0 @ p0, pl @ pl - p0 @ p0])
    try:
        cen = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return 0.0
    return float(np.linalg.norm(cen - p0))


# ---------------------------------------------------------------------- файлы .dat
def parse_dat(text: str):
    """(заголовок, точки N×2) из файла Selig или Lednicer."""
    lines = [ln.strip() for ln in text.splitlines()]
    title, rows = "", []
    for ln in lines:
        nums = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", ln)
        try:
            vals = [float(v) for v in nums] if len(nums) == 2 and re.fullmatch(r"[\s\d.eE+\-,;\t]*", ln) else None
        except ValueError:
            vals = None
        if vals is None:
            if not rows and not title:
                title = ln
            if rows:
                rows.append(None)                                    # разрыв (Lednicer)
            continue
        rows.append(vals)
    pts = [r for r in rows if r is not None]
    if len(pts) < 8:
        raise ValueError("в файле профиля меньше 8 точек координат")
    if pts[0][0] > 1.5 and pts[0][1] > 1.5:                          # Lednicer: число точек сверху и снизу
        nu, nl = int(pts[0][0]), int(pts[0][1])
        up, lo = np.array(pts[1:1 + nu]), np.array(pts[1 + nu:1 + nu + nl])
        return title, np.vstack([up[::-1], lo[1:]])
    return title, np.array(pts)


def from_dat(path) -> Airfoil:
    p = Path(path)
    title, pts = parse_dat(p.read_text(encoding="utf-8", errors="replace"))
    return Airfoil.from_points(p.stem, title or p.stem, "file", pts)


# ---------------------------------------------------------------------- база
@lru_cache(maxsize=1)
def _db_raw() -> dict:
    if not DB_FILE.exists():
        return {"x": [], "airfoils": {}}
    with gzip.open(DB_FILE, "rt", encoding="utf-8") as f:
        return json.load(f)


def database() -> dict:
    """{имя: {"title", "yu", "yl", thickness, x_thickness, camber, x_camber}} — встроенная база профилей
    (поверхности на общей косинусной сетке database_x())."""
    return _db_raw()["airfoils"]


def database_x() -> np.ndarray:
    return np.asarray(_db_raw()["x"], float)


def _key(s: str) -> str:
    return re.sub(r"[\s_\-]+", "", s.strip().lower().removesuffix(".dat"))


@lru_cache(maxsize=1)
def _index() -> dict:
    return {_key(k): k for k in database()}


@lru_cache(maxsize=256)
def get_airfoil(spec: str) -> Airfoil:
    """Профиль по строке wing.airfoil (NACA 4/5, имя из базы или путь к .dat)."""
    s = str(spec).strip()
    code = re.sub(r"^NACA[\s\-_]*", "", s, flags=re.I).strip()
    if re.fullmatch(r"\d{4}", code):
        return Airfoil.naca4(code)
    if re.fullmatch(r"\d{5}", code) and code[2] in "01" and code[0] not in "67":
        return Airfoil.naca5(code)                      # 6- и 7-я серии (64212, 65-415…) — из базы
    k = next((_index()[c] for c in (_key(s), _key("naca" + code), _key("n" + code)) if c in _index()), None)
    if k is not None:
        d = database()[k]
        return Airfoil(k, d["title"], "database", database_x(), d["yu"], d["yl"], raw=np.reshape(d["pts"], (-1, 2)))
    if s.lower().endswith(".dat") or "/" in s or "\\" in s:
        if Path(s).exists():
            return from_dat(s)
        raise ValueError(f"файл профиля не найден: {s}")
    raise ValueError(f"профиль «{s}» не найден: NACA 4/5-digit, имя из базы (aerocalc airfoil-search) или путь к .dat")


def resolve_name(spec: str) -> str:
    return get_airfoil(spec).name


def search(query: str = "", t_min: float = 0.0, t_max: float = 1.0, camber_min: float = -1.0,
           camber_max: float = 1.0, limit: int = 50) -> list[dict]:
    """Поиск по имени и описанию, фильтр по относительной толщине и кривизне (как на airfoiltools)."""
    q = _key(query) if query else ""
    words = [w for w in query.lower().split() if w] if query else []
    out = []
    for name, d in database().items():
        hay = (name + " " + d["title"]).lower()
        if q and q not in _key(hay) and not all(w in hay for w in words):
            continue
        if not (t_min <= d["thickness"] <= t_max and camber_min <= d["camber"] <= camber_max):
            continue
        out.append({"name": name, "title": d["title"], "thickness": d["thickness"], "x_thickness": d["x_thickness"],
                    "camber": d["camber"], "x_camber": d["x_camber"]})
    if q:
        out.sort(key=lambda r: (_key(r["name"]) != q, not _key(r["name"]).startswith(q), r["name"]))
    else:
        out.sort(key=lambda r: r["name"])
    return out[:limit] if limit else out
