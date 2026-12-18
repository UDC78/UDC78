"""Схема форм редактора самолёта (оболочка AeroCalc) из aerocalc/model.py: поля, значения по умолчанию,
подсказки из комментариев, перечисления «a | b | c». Результат — aerocalc/data/form_schema.json.

    python tools/build_schema.py          # пересобрать
    python tools/build_schema.py --check  # проверить, что схема актуальна (тест)
"""
from __future__ import annotations

import ast
import io
import json
import re
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from aerocalc.form_labels import LABELS, SECTIONS  # noqa: E402

SRC = ROOT / "aerocalc" / "model.py"
OUT = ROOT / "aerocalc" / "data" / "form_schema.json"


def comments(src: str) -> dict[int, str]:
    out = {}
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            out[tok.start[0]] = tok.string.lstrip("#").strip()
    return out


def build() -> dict:
    from dataclasses import fields, is_dataclass
    import aerocalc.model as M
    src = SRC.read_text(encoding="utf-8")
    com = comments(src)
    tree = ast.parse(src)
    lines = {}
    docs = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            docs[node.name] = (ast.get_docstring(node) or "").split("\n")[0]
            for st in node.body:
                if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                    lines[(node.name, st.target.id)] = st.lineno

    def field_list(cls, prefix):
        inst = cls()
        res = []
        for f in fields(cls):
            v = getattr(inst, f.name)
            key = f"{prefix}.{f.name}" if prefix else f.name
            if is_dataclass(v) or f.name == "components":
                continue
            c = com.get(lines.get((cls.__name__, f.name), -1), "")
            t = ("bool" if isinstance(v, bool) else "int" if isinstance(v, int) else
                 "float" if isinstance(v, float) else "str" if isinstance(v, str) else "json")
            item = {"key": key, "type": t, "default": v}
            opts = None
            m = re.match(r"^([\w.\-]+(?:\s*\|\s*[\w.\-]+)+)", c)
            if t == "str" and m:
                opts = [o.strip() for o in m.group(1).split("|")]
            elif t == "str" and re.search(r"\b\w+ — .*\| ", c):
                opts = re.findall(r"(\w[\w\-]*) — ", c)
            lab = LABELS.get(key)
            item["label"] = lab[0] if lab else (c.split(";")[0].split(",")[0] if c else f.name)
            if lab and len(lab) > 1:
                item["unit"] = lab[1]
            if lab and len(lab) > 2:
                opts = lab[2]
            if opts:
                item["options"] = opts
            if c:
                item["hint"] = c
            res.append(item)
        return res

    inst = M.Aircraft()
    sections = [{"key": "", "title": "Общие", "fields": field_list(M.Aircraft, "")}]
    for f in fields(M.Aircraft):
        v = getattr(inst, f.name)
        if is_dataclass(v):
            secs = [{"key": f.name, "title": SECTIONS.get(f.name, f.name), "doc": docs.get(type(v).__name__, ""),
                     "fields": field_list(type(v), f.name)}]
            for g in fields(type(v)):          # вложенные (wing.takeoff, structure.material …)
                gv = getattr(v, g.name)
                if is_dataclass(gv):
                    k = f"{f.name}.{g.name}"
                    secs.append({"key": k, "title": SECTIONS.get(k, k), "fields": field_list(type(gv), k),
                                 "parent": f.name})
            sections += secs
    return {"sections": sections, "order": [s["key"] for s in sections]}


if __name__ == "__main__":
    data = build()
    txt = json.dumps(data, ensure_ascii=False, indent=1) + "\n"
    if "--check" in sys.argv:
        sys.exit(0 if OUT.exists() and OUT.read_text(encoding="utf-8") == txt else 1)
    OUT.write_text(txt, encoding="utf-8")
    n = sum(len(s["fields"]) for s in data["sections"])
    print(f"{OUT}: {len(data['sections'])} разделов, {n} полей")
