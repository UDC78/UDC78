"""Сборка встроенной базы профилей aerocalc/data/airfoils.json.gz из папки файлов .dat
(база координат UIUC, например из пакета aerosandbox: aerosandbox/geometry/airfoil/airfoil_database).

    python tools/build_airfoil_db.py <папка с .dat>
"""
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aerocalc.airfoils import DB_FILE, Airfoil, _cos_x, parse_dat  # noqa: E402
from aerocalc.neuralfoil import RE_SET, kulfan_parameters, polar_from_kp  # noqa: E402


def main(src):
    out, bad = {}, []
    for f in sorted(Path(src).iterdir()):
        if not f.is_file() or f.suffix.lower() not in (".dat", ""):
            continue
        name = f.stem if f.suffix else f.name
        if name.lower() in {k.lower() for k in out}:
            continue
        try:
            title, pts = parse_dat(f.read_text(encoding="utf-8", errors="replace"))
            a = Airfoil.from_points(name, title or name, "database", pts)
            p = a.properties()
            if not (0.005 < p["thickness"] < 0.9) or (a.yu - a.yl).min() < -0.01:
                raise ValueError(f"подозрительная геометрия t/c={p['thickness']:.3f}")
        except Exception as e:                       # noqa: BLE001
            bad.append(f"{f.name}: {e}")
            continue
        kp = kulfan_parameters(a.raw)
        perf = {}
        for re in RE_SET:
            pol = polar_from_kp(kp, re)
            perf[f"{re:.0f}"] = [round(pol[k], 4) for k in ("cl_max", "alpha_stall_deg", "ld_max", "alpha_ld_max_deg",
                                                          "cd_min", "cl_at_ld_max", "min_confidence")]
        out[name] = {"kp": [round(float(v), 6) for v in (*kp["upper_weights"], *kp["lower_weights"],
                                                         kp["leading_edge_weight"], kp["TE_thickness"])],
                     "perf": perf,"title": " ".join((title or name).split()), "yu": [round(v, 5) for v in a.yu],
                     "yl": [round(v, 5) for v in a.yl],
                     "pts": [round(float(v), 6) for v in a.raw.ravel()],
                     **{k: round(p[k], 5) for k in ("thickness", "x_thickness", "camber", "x_camber", "te_thickness",
                                                    "le_radius")}}
    DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(DB_FILE, "wt", encoding="utf-8", compresslevel=9) as fh:
        json.dump({"source": "UIUC Airfoil Coordinates Database (via AeroSandbox, MIT)",
                   "perf_keys": ["cl_max", "alpha_stall_deg", "ld_max", "alpha_ld_max_deg", "cd_min", "cl_at_ld_max",
                                 "min_confidence"], "perf_ncrit": 9,
                   "x": [round(v, 6) for v in _cos_x(100)], "airfoils": out}, fh, ensure_ascii=False,
                  separators=(",", ":"))
    print(f"профилей: {len(out)}, пропущено: {len(bad)} → {DB_FILE} ({DB_FILE.stat().st_size / 1e6:.2f} МБ)")
    for b in bad:
        print("  -", b)


if __name__ == "__main__":
    main(sys.argv[1])
