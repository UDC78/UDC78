"""Интерактивный 3D-просмотрщик обтекания (самодостаточный HTML + WebGL, без внешних библиотек).

Показывает поверхность самолёта с картой давления Cp, анимированные линии тока, концевые вихри,
импортированные 3D-модели; позволяет загрузить дополнительную модель STL/OBJ прямо в браузере.
"""
from __future__ import annotations

import base64
import html
import json
import math
from pathlib import Path

import numpy as np

from .flow3d import flow_analysis

KIND_RU = {"wing": "крыло", "htail": "ГО", "vtail": "киль", "body": "фюзеляж/тело", "boom": "балка",
           "nacelle": "гондола", "store": "подвесной элемент", "visual": "3D-модель"}


def _b64(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


def prop_mesh(ac, n_seg: int = 6):
    """Лопасти и кок воздушного винта (одномоторный самолёт; в расчёте давления не участвует)."""
    from .stability import prop_x_from_nose
    p = ac.propulsion
    if p.type != "propeller" or p.engines != 1:
        return None
    x0, z0 = prop_x_from_nose(ac), p.thrust_line_z_m
    R = p.prop_diameter / 2
    c = max(p.prop_chord_ratio * p.prop_diameter, 0.01)
    V, F = [], []
    for k in range(max(p.prop_blades, 1)):
        ph = 2 * math.pi * k / max(p.prop_blades, 1) + math.pi / 2
        ey, ez = math.cos(ph), math.sin(ph)                # вдоль лопасти
        ty, tz = -ez, ey                                   # поперёк (в плоскости диска)
        base = len(V)
        for i in range(n_seg + 1):
            r = R * (0.15 + 0.85 * i / n_seg)
            w = c * (1.0 - 0.45 * (i / n_seg) ** 2) / 2
            for sgn in (-1, 1):
                V.append([x0 + sgn * 0.25 * w, r * ey + sgn * w * ty, z0 + r * ez + sgn * w * tz])
        for i in range(n_seg):
            a, b = base + 2 * i, base + 2 * i + 2
            F += [[a, b, a + 1], [a + 1, b, b + 1]]
    base = len(V)                                          # кок
    rs, ls = 0.16 * R, 0.4 * R * (1 if p.placement == "tractor" else -1)
    V.append([x0 - ls, 0.0, z0])
    for j in range(16):
        t = 2 * math.pi * j / 16
        V.append([x0, rs * math.cos(t), z0 + rs * math.sin(t)])
    for j in range(16):
        F.append([base, base + 1 + j, base + 1 + (j + 1) % 16])
    return np.array(V, float), np.array(F, np.int64), [x0, 0.0, z0]


def viewer_payload(ac, flow: dict, max_faces_visual: int = 60000) -> dict:
    fm = flow["model"]
    meshes = []
    for m in fm.meshes:
        mm = m if len(m.faces) <= max_faces_visual else m.decimated(max_faces_visual)
        meshes.append({"name": m.name, "kind": m.kind, "kind_ru": KIND_RU.get(m.kind, m.kind),
                       "pos": _b64(mm.vertices, "<f4"), "idx": _b64(mm.faces, "<u4"),
                       "nv": len(mm.vertices), "decimated": mm is not m, "_mesh": mm, "_orig": m})
    cases = []
    allcp = []
    for c in flow["cases"]:
        cps = []
        for md in meshes:
            s = next((x for x in c["surfaces"] if x["name"] == md["name"]), None)
            if s is None or s["cp"] is None:
                cps.append(None)
                continue
            cp = np.asarray(s["cp"], float)
            if md["decimated"] and len(cp) != md["nv"]:
                from .flow3d import _nearest
                cp = cp[_nearest(md["_orig"].vertices, md["_mesh"].vertices)]
            allcp.append(cp)
            cps.append(_b64(cp, "<f4"))
        lines = []
        for sl in c.get("streamlines", []):
            p = np.asarray(sl["points"], float)
            if len(p) < 2:
                continue
            lines.append({"p": _b64(p, "<f4"), "s": _b64(sl["speed"], "<f4"), "n": len(p)})
        cases.append({"alpha": c["alpha_deg"], "mach": c["mach"], "CL": c["CL_lattice"],
                      "CL_wing": c["CL_wing"], "CL_htail": c["CL_htail"], "cp": cps, "lines": lines})
    allcp = np.concatenate(allcp) if allcp else np.zeros(1)
    lo = float(min(np.percentile(allcp, 2.0), -0.2))        # без выбросов у кромок обечаек
    hi = float(max(np.percentile(allcp, 99.7), 0.2))
    for md in meshes:
        md.pop("_mesh")
        md.pop("_orig")
    pm = prop_mesh(ac)
    if pm is not None:
        meshes.append({"name": "Воздушный винт", "kind": "prop", "kind_ru": "винт", "pos": _b64(pm[0], "<f4"),
                       "idx": _b64(pm[1], "<u4"), "nv": len(pm[0]), "decimated": False, "hub": pm[2]})
        for c in cases:
            c["cp"].append(None)
    pf = fm.aero.pf
    return {"title": ac.name, "ref": fm.ref, "warnings": flow["warnings"], "meshes": meshes, "cases": cases,
            "cp_range": [lo, hi], "design": design_payload(ac, fm.aero),
            "info": {"S": pf.S, "b": pf.b, "mac": pf.mac, "airfoil": ac.wing.airfoil,
                     "certification": ac.operations.certification}}


def design_payload(ac, aero) -> dict:
    """Данные для редактора плеча оперения в просмотрщике (пересчёт устойчивости в браузере)."""
    from .stability import static_stability
    from .tail_arm import boom_sizing, is_twin_boom
    st = static_stability(ac, aero)
    d = {"ac": ac.to_dict(), "tail_type": ac.fuselage.tail_type, "twin": is_twin_boom(ac),
         "between": bool(ac.tail_booms.htail_between_booms), "twin_fins": bool(ac.tail_booms.twin_fins),
         "S": ac.wing.area, "c": st["mac_m"], "b": ac.wing.span, "h_ac": st["wing_ac_mac"],
         "a": st["wing_lift_slope"], "deda": st["downwash_gradient"], "cma_f": st["fuselage_cm_alpha"],
         "eta": ac.htail.efficiency, "sweep_h": ac.htail.sweep_c4_deg, "AR_h": st["htail_aspect_ratio"],
         "cg_fwd": ac.mass.cg_fwd, "cg_aft": ac.mass.cg_aft, "Sh": ac.htail.area, "Sv": ac.vtail.area,
         "lh": ac.htail.arm, "lv": ac.vtail.arm, "sp": ac.tail_booms.spacing_m,
         "x_split": ac.wing.x_le_root + aero.pf.cr, "boom_mpm": 0.0}
    if d["twin"]:
        bs = boom_sizing(ac, aero.pf, 1.4 * ac.operations.vmo_kt, 3.8)
        d["boom_mpm"] = bs["mass_total_kg"] / max(bs["length_m"], 1e-6)
    if ac.propulsion.type == "propeller":
        from .propsize import prop_sweep
        sw = prop_sweep(ac, aero, n=25)
        keys = ("diameter_m", "static_thrust_N", "roc_ms", "takeoff_m", "eta_cruise", "fuel_cruise_kg_h",
                "tip_mach_static", "tip_mach_cruise", "ground_clearance_m", "plume_clearance_m", "rail_clearance_m")
        d["prop"] = {"D": ac.propulsion.prop_diameter, "rpm": ac.propulsion.prop_rpm,
                     "rows": [{**{k: r.get(k) for k in keys}, "ok": r["ok"], "limits": r["limits"]}
                              for r in sw["rows"]],
                     "recommended": sw["recommended_m"], "goal": sw["goal_label"],
                     "range": sw["feasible_range_m"]}
    return d


def build_viewer_html(payload: dict) -> str:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return (_TEMPLATE.replace("__TITLE__", html.escape(payload["title"]))
            .replace("__DATA__", data))


def write_viewer(ac, path: str | Path, aero=None, alphas=None, mach=None, n_lines=70) -> dict:
    flow = flow_analysis(ac, aero, alphas, mach, True, n_lines)
    payload = viewer_payload(ac, flow)
    Path(path).write_text(build_viewer_html(payload), encoding="utf-8")
    return {"path": str(path), "cases": [{"alpha_deg": c["alpha_deg"], "CL": c["CL_lattice"]}
                                         for c in flow["cases"]], "warnings": flow["warnings"],
            "flow": flow}


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__ — обтекание и давление (AeroCalc)</title>
<style>
html,body{margin:0;height:100%;overflow:hidden;font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;
background:#0f1623;color:#e7ecf3}
canvas#gl{width:100%;height:100%;display:block;cursor:grab}
#panel{position:absolute;top:12px;left:12px;width:290px;max-height:calc(100% - 24px);overflow:auto;
background:rgba(20,28,42,.92);border:1px solid #2a3850;border-radius:10px;padding:12px 14px;font-size:13px;
box-shadow:0 6px 24px rgba(0,0,0,.35)}
#panel h1{font-size:15px;margin:0 0 2px}#panel .sub{color:#93a1b8;font-size:12px;margin-bottom:8px}
#panel h2{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:#93a1b8;margin:12px 0 6px}
label{display:flex;align-items:center;gap:6px;margin:3px 0;cursor:pointer}
select,input[type=number],button{background:#1b2638;color:#e7ecf3;border:1px solid #33445f;border-radius:6px;
padding:4px 6px;font-size:12px}
button{cursor:pointer}button:hover{background:#25344d}
.row{display:flex;gap:6px;flex-wrap:wrap;align-items:center}
.kv{display:grid;grid-template-columns:1fr auto;gap:2px 10px;font-variant-numeric:tabular-nums}
.kv span:nth-child(odd){color:#93a1b8}
#legend{position:absolute;right:18px;bottom:18px;background:rgba(20,28,42,.92);border:1px solid #2a3850;
border-radius:10px;padding:10px 12px;font-size:12px}
#legend canvas{display:block;margin:6px 0 2px}
.warn{background:#3a2c12;border-left:3px solid #f0a500;padding:5px 8px;margin:6px 0;font-size:12px}
.mesh-item{display:flex;align-items:center;gap:6px}.mesh-item small{color:#93a1b8}
#help{position:absolute;right:18px;top:14px;color:#93a1b8;font-size:12px;text-align:right;
background:rgba(20,28,42,.7);padding:6px 10px;border-radius:8px}
.sl{display:grid;grid-template-columns:1fr 60px;gap:0 6px;align-items:center;margin:4px 0}
.sl input[type=range]{grid-column:1/3;width:100%}.sl b{text-align:right;font-weight:600}
.bad{color:#ff7a7a}.okc{color:#7ee0a1}.note{color:#93a1b8;font-size:11px;margin-top:4px}
#nogl{position:absolute;inset:0;display:none;align-items:center;justify-content:center;font-size:16px}
</style></head><body>
<canvas id="gl"></canvas><div id="nogl">Браузер не поддерживает WebGL — откройте файл в Chrome, Edge, Firefox или Safari.</div>
<div id="panel">
 <h1 id="ttl"></h1><div class="sub">Обтекание и распределение давления · AeroCalc</div>
 <div id="warns"></div>
 <h2>Режим</h2>
 <div class="row"><select id="case"></select></div>
 <div class="kv" id="caseinfo" style="margin-top:6px"></div>
 <h2>Слои</h2>
 <label><input type="checkbox" id="cp" checked> Давление Cp на поверхности</label>
 <label><input type="checkbox" id="lines" checked> Линии тока</label>
 <label><input type="checkbox" id="anim" checked> Анимация потока (частицы)</label>
 <label><input type="checkbox" id="wire"> Сетка панелей</label>
 <label><input type="checkbox" id="mirror"> Только правая половина</label>
 <h2>Редактор: оперение и винт</h2><div id="design"></div>
 <h2>Элементы</h2><div id="meshes"></div>
 <h2>Своя 3D-модель (STL/OBJ)</h2>
 <div class="row"><input type="file" id="file" accept=".stl,.obj" style="max-width:100%"></div>
 <div class="row" style="margin-top:6px">x<input type="number" id="mx" value="0" step="0.1" style="width:52px">
  y<input type="number" id="my" value="0" step="0.1" style="width:52px">z<input type="number" id="mz" value="0" step="0.1" style="width:52px"></div>
 <div class="row" style="margin-top:4px">масштаб<input type="number" id="ms" value="1" step="0.001" style="width:70px">
  <select id="mu"><option value="1">м</option><option value="0.001">мм</option><option value="0.01">см</option><option value="0.0254">дюйм</option></select></div>
 <div class="sub" style="margin-top:4px">Модель в браузере только отображается. Чтобы учесть её в расчёте давления
  и сопротивления, добавьте её в блок <code>components</code> исходных данных.</div>
 <h2>Вид</h2>
 <div class="row"><button data-v="iso">Изометрия</button><button data-v="top">Сверху</button>
  <button data-v="side">Сбоку</button><button data-v="front">Спереди</button><button id="shot">PNG</button></div>
</div>
<div id="help">ЛКМ — вращение · ПКМ/Shift — сдвиг · колесо — масштаб</div>
<div id="legend"><b id="legt">Коэффициент давления Cp</b><canvas id="leg" width="220" height="14"></canvas>
 <div style="display:flex;justify-content:space-between" id="legl"></div>
 <div style="color:#93a1b8;margin-top:4px" id="legn">синий — разрежение, красный — торможение</div>
 <div style="margin-top:8px"><b>Скорость в линиях тока V/V∞</b></div>
 <div style="height:10px;border-radius:2px;margin-top:4px;background:linear-gradient(90deg,#40bfff,#8cff8c,#ffd940)"></div>
 <div style="display:flex;justify-content:space-between" id="sleg"></div></div>
<script>
"use strict";
const D = __DATA__;
const $ = s => document.querySelector(s);
function dec(b64, T){const s=atob(b64);const u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);return new T(u.buffer);}
const cv = $("#gl");
const gl = cv.getContext("webgl2",{antialias:true,preserveDrawingBuffer:true}) ||
           cv.getContext("webgl",{antialias:true,preserveDrawingBuffer:true});
if(!gl){$("#nogl").style.display="flex";throw new Error("no webgl");}
const isGL2 = typeof WebGL2RenderingContext!=="undefined" && gl instanceof WebGL2RenderingContext;
if(!isGL2 && !gl.getExtension("OES_element_index_uint")) console.warn("uint indices unsupported");
// ---------- математика 4x4 (столбцовый порядок)
const M4={
 mul(a,b){const o=new Float32Array(16);for(let i=0;i<4;i++)for(let j=0;j<4;j++){let s=0;for(let k=0;k<4;k++)s+=a[k*4+j]*b[i*4+k];o[i*4+j]=s;}return o;},
 persp(f,asp,n,fa){const t=1/Math.tan(f/2),o=new Float32Array(16);o[0]=t/asp;o[5]=t;o[10]=(fa+n)/(n-fa);o[11]=-1;o[14]=2*fa*n/(n-fa);return o;},
 look(e,c,u){const z=norm(sub(e,c)),x=norm(cross(u,z)),y=cross(z,x);
  return new Float32Array([x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,-dot(x,e),-dot(y,e),-dot(z,e),1]);}};
function sub(a,b){return[a[0]-b[0],a[1]-b[1],a[2]-b[2]]}function dot(a,b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]}
function cross(a,b){return[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]}
function norm(a){const l=Math.hypot(a[0],a[1],a[2])||1;return[a[0]/l,a[1]/l,a[2]/l]}
// ---------- шейдеры
const V_MESH=`attribute vec3 p;attribute vec3 n;attribute float s;uniform mat4 mvp;
varying vec3 vn;varying float vs;varying vec3 vp;void main(){vn=n;vs=s;vp=p;gl_Position=mvp*vec4(p,1.);}`;
const F_MESH=`precision highp float;varying vec3 vn;varying float vs;varying vec3 vp;uniform int mode;uniform vec3 col;
uniform vec2 rng;uniform vec3 ld;uniform vec3 eye;uniform float cy;
vec3 cmap(float t){t=clamp(t,0.,1.);
 vec3 c0=vec3(.10,.22,.62),c1=vec3(.27,.55,.93),c2=vec3(.93,.94,.95),c3=vec3(.96,.55,.32),c4=vec3(.70,.08,.12);
 if(t<.25)return mix(c0,c1,t*4.);if(t<.5)return mix(c1,c2,(t-.25)*4.);if(t<.75)return mix(c2,c3,(t-.5)*4.);return mix(c3,c4,(t-.75)*4.);}
void main(){if(vp.y<cy)discard;vec3 N=normalize(vn);vec3 V=normalize(eye-vp);if(dot(N,V)<0.)N=-N;
 float df=.38+.62*max(dot(N,normalize(ld)),0.);float sp=pow(max(dot(N,normalize(normalize(ld)+V)),0.),40.)*.25;
 vec3 c=col;if(mode==1){float t=vs<0.?.5*(1.-vs/rng.x):.5+.5*vs/rng.y;c=cmap(t);}
 gl_FragColor=vec4(c*df+sp,1.);}`;
const V_LINE=`attribute vec3 p;attribute float a;attribute float s;uniform mat4 mvp;uniform float ps;varying float va;varying float vs;varying float vy;
void main(){va=a;vs=s;vy=p.y;gl_Position=mvp*vec4(p,1.);gl_PointSize=ps;}`;
const F_LINE=`precision highp float;varying float va;varying float vs;varying float vy;uniform float t;uniform int anim;uniform vec2 sr;uniform float cy;uniform float ps;
vec3 smap(float x){x=clamp(x,0.,1.);return mix(mix(vec3(.25,.75,1.),vec3(.55,1.,.55),smoothstep(0.,.5,x)),vec3(1.,.85,.25),smoothstep(.5,1.,x));}
void main(){if(vy<cy)discard;float k=(vs-sr.x)/(sr.y-sr.x);vec3 c=smap(k);float al=.5;
 if(ps>0.){if(length(gl_PointCoord-.5)>.5)discard;float f=fract(va*.25-t*.5);al=smoothstep(.9,1.,f);if(al<.02)discard;c=mix(c,vec3(1.),.35);}
 else if(anim==1){float f=fract(va*.25-t*.5);al=.28+.6*smoothstep(.75,1.,f);}gl_FragColor=vec4(c,al);}`;
const V_WIRE=`attribute vec3 p;uniform mat4 mvp;varying float vy;void main(){vy=p.y;gl_Position=mvp*vec4(p,1.);}`;
const F_WIRE=`precision mediump float;varying float vy;uniform float cy;void main(){if(vy<cy)discard;gl_FragColor=vec4(.05,.07,.1,.45);}`;
function prog(vs,fs){const p=gl.createProgram();for(const [t,src] of [[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){
 const sh=gl.createShader(t);gl.shaderSource(sh,src);gl.compileShader(sh);if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw gl.getShaderInfoLog(sh);gl.attachShader(p,sh);}
 gl.linkProgram(p);if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw gl.getProgramInfoLog(p);return p;}
const PM=prog(V_MESH,F_MESH),PL=prog(V_LINE,F_LINE),PW=prog(V_WIRE,F_WIRE);
function buf(data,target=gl.ARRAY_BUFFER){const b=gl.createBuffer();gl.bindBuffer(target,b);gl.bufferData(target,data,gl.STATIC_DRAW);return b;}
function attr(p,name,b,size){const l=gl.getAttribLocation(p,name);if(l<0)return;gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.enableVertexAttribArray(l);gl.vertexAttribPointer(l,size,gl.FLOAT,false,0,0);}
function off(p,name){const l=gl.getAttribLocation(p,name);if(l>=0)gl.disableVertexAttribArray(l);}
// ---------- сетки
const PALETTE={boom:[.70,.74,.80],wing:[.78,.81,.86],htail:[.78,.81,.86],vtail:[.74,.77,.83],body:[.82,.84,.88],nacelle:[.66,.69,.75],store:[.86,.78,.55],visual:[.62,.78,.70],prop:[.35,.38,.44]};
function normals(P,I){const N=new Float32Array(P.length);for(let f=0;f<I.length;f+=3){const a=I[f]*3,b=I[f+1]*3,c=I[f+2]*3;
 const u=[P[b]-P[a],P[b+1]-P[a+1],P[b+2]-P[a+2]],v=[P[c]-P[a],P[c+1]-P[a+1],P[c+2]-P[a+2]],n=cross(u,v);
 for(const k of [a,b,c]){N[k]+=n[0];N[k+1]+=n[1];N[k+2]+=n[2];}}return N;}
function edges(I){const set=new Set(),out=[];for(let f=0;f<I.length;f+=3)for(let e=0;e<3;e++){let a=I[f+e],b=I[f+(e+1)%3];if(a>b)[a,b]=[b,a];
 const k=a*4294967296+b;if(!set.has(k)){set.add(k);out.push(a,b);}}return new Uint32Array(out);}
const meshes=[];
function addMesh(m,P,I,cps){const o={name:m.name,kind:m.kind,kind_ru:m.kind_ru,visible:true,n:I.length,user:!!m.user};
 o.pb=buf(P);o.nb=buf(normals(P,I));o.P0=P.slice();o.ib=buf(I,gl.ELEMENT_ARRAY_BUFFER);o.P=P;o.I=I;
 o.sb=buf(new Float32Array(P.length/3));o.cps=cps||[];o.hasCp=false;meshes.push(o);return o;}
D.meshes.forEach((m,i)=>addMesh(m,dec(m.pos,Float32Array),dec(m.idx,Uint32Array),D.cases.map(c=>c.cp[i])));
// bbox
let lo=[1e9,1e9,1e9],hi=[-1e9,-1e9,-1e9];
for(const m of meshes)for(let i=0;i<m.P.length;i+=3)for(let k=0;k<3;k++){const v=k==1?Math.abs(m.P[i+k]):m.P[i+k];lo[k]=Math.min(lo[k],k==1?-v:v);hi[k]=Math.max(hi[k],v);}
const ctr=[(lo[0]+hi[0])/2,0,(lo[2]+hi[2])/2],R0=Math.hypot(hi[0]-lo[0],hi[1]-lo[1],hi[2]-lo[2]);
// ---------- линии тока
let lineSets=[];
function buildLines(ci){for(const L of lineSets){gl.deleteBuffer(L.pb);gl.deleteBuffer(L.ab);gl.deleteBuffer(L.sb);}lineSets=[];
 const c=D.cases[ci];let smin=1e9,smax=-1e9;
 for(const l of c.lines){const P=dec(l.p,Float32Array),S=dec(l.s,Float32Array),A=new Float32Array(l.n);let acc=0;
  for(let i=1;i<l.n;i++){acc+=Math.hypot(P[i*3]-P[i*3-3],P[i*3+1]-P[i*3-2],P[i*3+2]-P[i*3-1]);A[i]=acc;}
  for(const s of S){smin=Math.min(smin,s);smax=Math.max(smax,s);}
  lineSets.push({pb:buf(P),ab:buf(A),sb:buf(S),n:l.n});}
 sRange=[Math.max(smin,.4),Math.min(smax,1.6)];if(sRange[1]-sRange[0]<.05)sRange=[.8,1.2];
 $("#sleg").innerHTML=`<span>${sRange[0].toFixed(2)}</span><span>${sRange[1].toFixed(2)}</span>`;}
let sRange=[.8,1.2];
// ---------- камера
let yaw=-2.35,pitch=.42,dist=R0*1.25,tgt=ctr.slice();
const VIEWS={iso:[-2.35,.42],top:[-Math.PI/2,1.55],side:[-Math.PI/2,0.0],front:[Math.PI,0.05]};
function eyePos(){return[tgt[0]+dist*Math.cos(pitch)*Math.cos(yaw),tgt[1]+dist*Math.cos(pitch)*Math.sin(yaw),tgt[2]+dist*Math.sin(pitch)];}
let drag=null;
cv.addEventListener("contextmenu",e=>e.preventDefault());
cv.addEventListener("pointerdown",e=>{drag={x:e.clientX,y:e.clientY,b:e.button,sh:e.shiftKey};cv.setPointerCapture(e.pointerId);cv.style.cursor="grabbing";});
cv.addEventListener("pointerup",()=>{drag=null;cv.style.cursor="grab";});
cv.addEventListener("pointermove",e=>{if(!drag)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;drag.x=e.clientX;drag.y=e.clientY;
 if(drag.b===2||drag.sh){const e0=eyePos(),f=norm(sub(tgt,e0)),r=norm(cross(f,[0,0,1])),u=cross(r,f),k=dist*.0015;
  for(let i=0;i<3;i++)tgt[i]+=(-dx*r[i]+dy*u[i])*k;}else{yaw-=dx*.006;pitch=Math.max(-1.55,Math.min(1.55,pitch+dy*.006));}});
cv.addEventListener("wheel",e=>{e.preventDefault();dist*=Math.exp(e.deltaY*.0012);dist=Math.max(R0*.05,Math.min(dist,R0*8));},{passive:false});
document.querySelectorAll("[data-v]").forEach(b=>b.onclick=()=>{[yaw,pitch]=VIEWS[b.dataset.v];tgt=ctr.slice();dist=R0*1.25;});
// ---------- интерфейс
$("#ttl").textContent=D.title;
for(const w of D.warnings){const d=document.createElement("div");d.className="warn";d.textContent=w;$("#warns").appendChild(d);}
D.cases.forEach((c,i)=>{const o=document.createElement("option");o.value=i;o.textContent=`α = ${c.alpha.toFixed(1)}°, M = ${c.mach.toFixed(2)}`;$("#case").appendChild(o);});
let ci=0;
function setCase(i){ci=i;const c=D.cases[i];
 meshes.forEach(m=>{const b=m.cps[i];m.hasCp=!!b;if(b){gl.bindBuffer(gl.ARRAY_BUFFER,m.sb);gl.bufferData(gl.ARRAY_BUFFER,dec(b,Float32Array),gl.STATIC_DRAW);}});
 buildLines(i);
 $("#caseinfo").innerHTML=`<span>CL (крыло + ГО)</span><span>${c.CL.toFixed(3)}</span><span>CL крыла</span><span>${c.CL_wing.toFixed(3)}</span>
 <span>CL ГО (на S крыла)</span><span>${c.CL_htail.toFixed(3)}</span><span>Линий тока</span><span>${c.lines.length}</span>
 <span>Площадь / размах</span><span>${D.info.S.toFixed(1)} м² / ${D.info.b.toFixed(2)} м</span>`;}
$("#case").onchange=e=>setCase(+e.target.value);
function meshList(){const box=$("#meshes");box.innerHTML="";meshes.forEach((m,i)=>{const l=document.createElement("label");l.className="mesh-item";
 l.innerHTML=`<input type="checkbox" ${m.visible?"checked":""}> ${m.name} <small>${m.kind_ru}</small>`+(m.user?` <button style="margin-left:auto">✕</button>`:"");
 l.querySelector("input").onchange=e=>{m.visible=e.target.checked;};
 if(m.user)l.querySelector("button").onclick=ev=>{ev.preventDefault();meshes.splice(i,1);meshList();};box.appendChild(l);});}
meshList();

// ---------- редактор плеча оперения: геометрия и устойчивость пересчитываются в браузере
const DS=D.design;
const ED={lh:DS.lh,lv:DS.lv,Sh:DS.Sh,sp:DS.sp,link:true,D:DS.prop?DS.prop.D:0};
const HUB=(D.meshes.find(m=>m.kind==="prop")||{}).hub;
function bb(m){let a=1e9,b=-1e9;for(let i=0;i<m.P0.length;i+=3){a=Math.min(a,m.P0[i]);b=Math.max(b,m.P0[i]);}return[a,b];}
const G0={};
for(const m of meshes){if(m.user)continue;const [a,b]=bb(m);
 if(m.kind==="htail")G0.h=[a,b];if(m.kind==="vtail"&&!G0.v)G0.v=[a,b];if(m.kind==="boom"&&!G0.boom)G0.boom=[a,b];}
function tailSlope(A,sw){const t=Math.tan(sw*Math.PI/180);return 2*Math.PI*A/(2+Math.sqrt(4+A*A*(1+t*t)/0.9025));}
function stab(){const ARh=DS.twin&&DS.between?ED.sp*ED.sp/ED.Sh:DS.AR_h,at=tailSlope(ARh,DS.sweep_h);
 const VH=ED.Sh*ED.lh/(DS.S*DS.c),VV=DS.Sv*ED.lv/(DS.S*DS.b);
 const hn=DS.h_ac+DS.eta*VH*at/DS.a*(1-DS.deda)-DS.cma_f/DS.a;
 return{VH,VV,hn,smA:hn-DS.cg_aft,smF:hn-DS.cg_fwd,ARh};}
function setPos(m,P){gl.bindBuffer(gl.ARRAY_BUFFER,m.pb);gl.bufferData(gl.ARRAY_BUFFER,P,gl.STATIC_DRAW);
 gl.bindBuffer(gl.ARRAY_BUFFER,m.nb);gl.bufferData(gl.ARRAY_BUFFER,normals(P,m.I),gl.STATIC_DRAW);m.P=P;}
function applyGeom(){const dH=ED.lh-DS.lh,dV=ED.lv-DS.lv,dsp=(ED.sp-DS.sp)/2;let endShift=0;
 const tt=DS.tail_type;
 // ГО
 let hScaleX=1,hScaleY=1,hShift=dH;
 if(DS.twin&&DS.between){hScaleY=ED.sp/DS.sp;hScaleX=(ED.Sh/ED.sp)/(DS.Sh/DS.sp);}
 else{hScaleX=hScaleY=Math.sqrt(ED.Sh/DS.Sh);}
 if(tt==="T")hShift=dV;
 let hEnd=0;
 if(G0.h){const c0=G0.h[1]-G0.h[0],c1=c0*hScaleX,x0=G0.h[0]-0.25*(c1-c0)+hShift;hEnd=x0+c1-G0.h[1];}
 const vEnd=dV;
 endShift=Math.max(hEnd,vEnd);
 for(const m of meshes){if(m.user)continue;const P0=m.P0,P=new Float32Array(P0.length);P.set(P0);
  if(m.kind==="htail"&&G0.h){const c0=G0.h[1]-G0.h[0],x0=G0.h[0]-0.25*(c0*hScaleX-c0)+hShift;
   for(let i=0;i<P.length;i+=3){P[i]=x0+(P0[i]-G0.h[0])*hScaleX;P[i+1]=P0[i+1]*hScaleY;}}
  else if(m.kind==="vtail"){for(let i=0;i<P.length;i+=3){P[i]=P0[i]+dV;if(DS.twin&&DS.twin_fins)P[i+1]=P0[i+1]+Math.sign(P0[i+1])*dsp;}}
  else if(m.kind==="boom"&&G0.boom){const xs=G0.boom[0],L0=G0.boom[1]-xs,k=(L0+endShift)/L0;
   for(let i=0;i<P.length;i+=3){P[i]=xs+(P0[i]-xs)*k;P[i+1]=P0[i+1]+(m.name.includes("лев")?-dsp:dsp);}}
  else if(m.kind==="body"&&!DS.twin&&m.name==="Фюзеляж"){const xs=DS.x_split;let L=-1e9;for(let i=0;i<P0.length;i+=3)L=Math.max(L,P0[i]);
   const k=(L-xs+Math.max(dH,dV))/(L-xs);for(let i=0;i<P.length;i+=3)if(P0[i]>xs)P[i]=xs+(P0[i]-xs)*k;}
  else if(m.kind==="prop"&&HUB&&DS.prop){const k=ED.D/DS.prop.D,sx=!DS.twin&&HUB[0]>DS.x_split?Math.max(dH,dV):0;
   for(let i=0;i<P.length;i+=3){P[i]=P0[i]+sx;P[i+1]=HUB[1]+(P0[i+1]-HUB[1])*k;P[i+2]=HUB[2]+(P0[i+2]-HUB[2])*k;}}
  else continue;
  setPos(m,P);}
 return G0.boom?(G0.boom[1]-G0.boom[0]+endShift):0;}
function slider(key,label,min,max,step,unit){const d=document.createElement("div");d.className="sl";
 d.innerHTML=`<span>${label}</span><b id="v_${key}"></b><input type="range" id="r_${key}" min="${min}" max="${max}" step="${step}" value="${ED[key]}">`;
 $("#design").appendChild(d);const r=d.querySelector("input");
 r.oninput=()=>{const old=ED[key];ED[key]=+r.value;
  if(ED.link&&key==="lh"){ED.lv=Math.max(ED.lv+(ED.lh-old),0.1);$("#r_lv").value=ED.lv;}
  if(ED.link&&key==="lv"){ED.lh=Math.max(ED.lh+(ED.lv-old),0.1);$("#r_lh").value=ED.lh;}
  update();};}
const rr=(x,k0,k1)=>[+(x*k0).toFixed(2),+(x*k1).toFixed(2)];
slider("lh","Плечо ГО, м",...rr(DS.lh,0.5,1.8),0.01);
slider("lv","Плечо ВО, м",...rr(DS.lv,0.5,1.8),0.01);
slider("Sh","Площадь ГО, м²",...rr(DS.Sh,0.5,1.8),0.005);
if(DS.twin)slider("sp","Расстояние между балками, м",...rr(DS.sp,0.5,1.8),0.01);
if(DS.prop){const rw=DS.prop.rows;slider("D","Диаметр винта, м",rw[0].diameter_m,rw[rw.length-1].diameter_m,0.005);}
function propAt(D){const rw=DS.prop.rows;let i=0;while(i<rw.length-2&&rw[i+1].diameter_m<D)i++;
 const a=rw[i],b=rw[i+1],t=Math.min(Math.max((D-a.diameter_m)/(b.diameter_m-a.diameter_m),0),1),o={};
 for(const k in a){if(typeof a[k]==="number"&&typeof b[k]==="number")o[k]=a[k]+(b[k]-a[k])*t;else o[k]=a[k];}
 const nb=t<0.5?a:b;o.ok=nb.ok;o.limits=nb.limits;return o;}
(function(){const l=document.createElement("label");l.innerHTML=`<input type="checkbox" id="link" checked> Менять плечи ГО и ВО вместе`;
 $("#design").appendChild(l);l.querySelector("input").onchange=e=>{ED.link=e.target.checked;};
 const k=document.createElement("div");k.className="kv";k.id="dres";k.style.marginTop="6px";$("#design").appendChild(k);
 const row=document.createElement("div");row.className="row";row.style.marginTop="6px";
 row.innerHTML=`<button id="dl">Скачать JSON</button><button id="rst">Сброс</button>`;$("#design").appendChild(row);
 const n=document.createElement("div");n.className="note";n.id="dnote";$("#design").appendChild(n);})();
function update(){for(const k of ["lh","lv","Sh","sp","D"]){const e=$("#v_"+k);if(e)e.textContent=ED[k].toFixed(k==="Sh"||k==="D"?3:2);}
 const L=applyGeom(),s=stab();const cls=v=>v<0.05?"bad":"okc";
 let h=`<span>V_ГО / V_ВО</span><span>${s.VH.toFixed(3)} / ${s.VV.toFixed(4)}</span>
 <span>Фокус, % САХ</span><span>${(100*s.hn).toFixed(1)}</span>
 <span>Запас (зад. центр.)</span><span class="${cls(s.smA)}">${(100*s.smA).toFixed(1)} %</span>
 <span>Запас (пер. центр.)</span><span>${(100*s.smF).toFixed(1)} %</span>`;
 if(DS.twin)h+=`<span>Удлинение ГО</span><span>${s.ARh.toFixed(2)}</span><span>Длина балки</span><span>${L.toFixed(2)} м</span>
 <span>Масса балок ≈</span><span>${(DS.boom_mpm*L).toFixed(1)} кг</span>`;
 if(DS.prop){const q=propAt(ED.D),f=(v,n)=>v==null?"—":v.toFixed(n);
  h+=`<span style="grid-column:1/3;margin-top:6px;color:#93a1b8">Винт, D = ${ED.D.toFixed(2)} м, ${DS.prop.rpm.toFixed(0)} об/мин</span>
  <span>Тяга на месте</span><span>${f(q.static_thrust_N,0)} Н</span>
  <span>Vy у земли</span><span>${f(q.roc_ms,2)} м/с</span>
  <span>Взлётная дистанция</span><span>${f(q.takeoff_m,0)} м</span>
  <span>КПД / расход в крейсере</span><span>${f(q.eta_cruise,3)} / ${f(q.fuel_cruise_kg_h,2)} кг/ч</span>
  <span>Mконца: место / крейсер</span><span>${f(q.tip_mach_static,2)} / ${f(q.tip_mach_cruise,2)}</span>`;
  if(q.ground_clearance_m!=null)h+=`<span>Зазор до земли</span><span>${f(q.ground_clearance_m,2)} м</span>`;
  if(q.plume_clearance_m!=null)h+=`<span>Зазор до струи ускорителя</span><span>${f(q.plume_clearance_m,2)} м</span>`;
  h+=`<span>Ограничения</span><span class="${q.ok?"okc":"bad"}">${q.ok?"выполнены":"нарушены"}</span>`;
  if(!q.ok)h+=`<span style="grid-column:1/3" class="bad">${q.limits.join("; ")}</span>`;
  if(DS.prop.recommended)h+=`<span style="grid-column:1/3;color:#93a1b8">Рекомендуемый D = ${DS.prop.recommended.toFixed(2)} м (${DS.prop.goal})</span>`;}
 $("#dres").innerHTML=h;
 const changed=Math.abs(ED.lh-DS.lh)+Math.abs(ED.lv-DS.lv)+Math.abs(ED.Sh-DS.Sh)+Math.abs(ED.sp-DS.sp)+(DS.prop?Math.abs(ED.D-DS.prop.D):0)>1e-6;
 $("#dnote").textContent=changed?"Геометрия изменена. Cp и линии тока показаны для исходной геометрии — скачайте JSON и пересчитайте: aerocalc analyze файл.json":
  "Двигайте ползунки: оперение и "+(DS.twin?"балки":"хвостовая часть фюзеляжа")+" перестраиваются, устойчивость пересчитывается"+(DS.prop?"; диаметр винта — тяга, Vy, КПД, Mконца и зазоры по расчёту подбора винта":"")+".";}
$("#dl").onclick=()=>{const a=JSON.parse(JSON.stringify(DS.ac));a.htail.arm=+ED.lh.toFixed(3);a.vtail.arm=+ED.lv.toFixed(3);
 a.htail.area=+ED.Sh.toFixed(4);if(DS.twin){a.tail_booms.spacing_m=+ED.sp.toFixed(3);}
 else a.htail.aspect_ratio=DS.AR_h;
 if(DS.prop)a.propulsion.prop_diameter=+ED.D.toFixed(3);
 const bl=new Blob([JSON.stringify(a,null,2)],{type:"application/json"}),u=URL.createObjectURL(bl),e=document.createElement("a");
 e.href=u;e.download=(a.name||"aircraft").replace(/[^\wа-яА-ЯёЁ-]+/g,"_")+"_edit.json";e.click();setTimeout(()=>URL.revokeObjectURL(u),1000);};
$("#rst").onclick=()=>{Object.assign(ED,{lh:DS.lh,lv:DS.lv,Sh:DS.Sh,sp:DS.sp,D:DS.prop?DS.prop.D:0});for(const k of ["lh","lv","Sh","sp","D"]){const r=$("#r_"+k);if(r)r.value=ED[k];}update();};
update();
// легенда
(function(){const c=$("#leg"),x=c.getContext("2d"),g=x.createLinearGradient(0,0,220,0);
 [[0,"#1a389e"],[.25,"#458ced"],[.5,"#eef0f2"],[.75,"#f58c52"],[1,"#b3141f"]].forEach(([o,cc])=>g.addColorStop(o,cc));x.fillStyle=g;x.fillRect(0,0,220,14);
 const [a,b]=D.cp_range;$("#legl").innerHTML=`<span>${a.toFixed(2)}</span><span>0</span><span>${b.toFixed(2)}</span>`;})();
// загрузка своей модели
function parseSTL(buf){const dv=new DataView(buf);if(buf.byteLength>=84){const n=dv.getUint32(80,true);if(84+50*n===buf.byteLength){
 const P=new Float32Array(n*9);for(let i=0;i<n;i++)for(let k=0;k<9;k++)P[i*9+k]=dv.getFloat32(84+i*50+12+k*4,true);
 const I=new Uint32Array(n*3);for(let i=0;i<n*3;i++)I[i]=i;return[P,I];}}
 const t=new TextDecoder().decode(buf),v=[];for(const m of t.matchAll(/vertex\s+(\S+)\s+(\S+)\s+(\S+)/g))v.push(+m[1],+m[2],+m[3]);
 const P=new Float32Array(v),I=new Uint32Array(P.length/3);for(let i=0;i<I.length;i++)I[i]=i;return[P,I];}
function parseOBJ(txt){const v=[],f=[];for(const ln of txt.split(/\r?\n/)){const p=ln.trim().split(/\s+/);
 if(p[0]==="v")v.push(+p[1],+p[2],+p[3]);else if(p[0]==="f"){const id=p.slice(1).map(s=>{const k=parseInt(s.split("/")[0]);return k>0?k-1:v.length/3+k;});
 for(let k=1;k<id.length-1;k++)f.push(id[0],id[k],id[k+1]);}}return[new Float32Array(v),new Uint32Array(f)];}
$("#file").onchange=async e=>{const fl=e.target.files[0];if(!fl)return;const name=fl.name;let P,I;
 try{if(/\.obj$/i.test(name))[P,I]=parseOBJ(await fl.text());else[P,I]=parseSTL(await fl.arrayBuffer());}catch(err){alert("Не удалось прочитать модель: "+err);return;}
 if(!P.length){alert("В файле нет геометрии");return;}
 const s=(+$("#ms").value||1)*(+$("#mu").value),off=[+$("#mx").value,+$("#my").value,+$("#mz").value];
 for(let i=0;i<P.length;i+=3)for(let k=0;k<3;k++)P[i+k]=P[i+k]*s+off[k];
 const m=addMesh({name,kind:"visual",kind_ru:"загружена",user:true},P,I,null);m.user=true;meshList();e.target.value="";};
$("#shot").onclick=()=>{const a=document.createElement("a");a.download="aerocalc_flow.png";a.href=cv.toDataURL("image/png");a.click();};
// ---------- отрисовка
function resize(){const r=window.devicePixelRatio||1,w=cv.clientWidth*r|0,h=cv.clientHeight*r|0;if(cv.width!==w||cv.height!==h){cv.width=w;cv.height=h;}gl.viewport(0,0,cv.width,cv.height);}
const t0=performance.now();
function frame(){resize();gl.clearColor(.06,.086,.137,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);
 const e=eyePos(),mvp=M4.mul(M4.persp(.75,cv.width/cv.height,R0*.01,R0*30),M4.look(e,tgt,[0,0,1]));
 const half=$("#mirror").checked,useCp=$("#cp").checked,t=(performance.now()-t0)/1000;
 const cy=half?-1e-3:-1e9;
 gl.useProgram(PM);gl.uniformMatrix4fv(gl.getUniformLocation(PM,"mvp"),false,mvp);
 gl.uniform3fv(gl.getUniformLocation(PM,"ld"),[-.4,-.5,.8]);gl.uniform3fv(gl.getUniformLocation(PM,"eye"),e);
 gl.uniform1f(gl.getUniformLocation(PM,"cy"),cy);gl.uniform2fv(gl.getUniformLocation(PM,"rng"),[Math.min(D.cp_range[0],-.05),Math.max(D.cp_range[1],.05)]);
 gl.enable(gl.POLYGON_OFFSET_FILL);gl.polygonOffset(1,1);
 for(const m of meshes){if(!m.visible)continue;
  attr(PM,"p",m.pb,3);attr(PM,"n",m.nb,3);attr(PM,"s",m.sb,1);
  gl.uniform1i(gl.getUniformLocation(PM,"mode"),useCp&&m.hasCp?1:0);gl.uniform3fv(gl.getUniformLocation(PM,"col"),PALETTE[m.kind]||PALETTE.visual);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,m.ib);
  gl.drawElements(gl.TRIANGLES,m.n,gl.UNSIGNED_INT,0);}
 off(PM,"s");gl.disable(gl.POLYGON_OFFSET_FILL);
 if($("#wire").checked){gl.useProgram(PW);gl.uniformMatrix4fv(gl.getUniformLocation(PW,"mvp"),false,mvp);gl.uniform1f(gl.getUniformLocation(PW,"cy"),cy);
  gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
  for(const m of meshes){if(!m.visible)continue;if(!m.eb){const E=edges(m.I);m.eb=buf(E,gl.ELEMENT_ARRAY_BUFFER);m.ne=E.length;}
   attr(PW,"p",m.pb,3);gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,m.eb);gl.drawElements(gl.LINES,m.ne,gl.UNSIGNED_INT,0);}gl.disable(gl.BLEND);}
 if($("#lines").checked){gl.useProgram(PL);gl.uniformMatrix4fv(gl.getUniformLocation(PL,"mvp"),false,mvp);
  gl.uniform1f(gl.getUniformLocation(PL,"t"),t);gl.uniform1i(gl.getUniformLocation(PL,"anim"),$("#anim").checked?1:0);
  gl.uniform2fv(gl.getUniformLocation(PL,"sr"),sRange);gl.uniform1f(gl.getUniformLocation(PL,"cy"),cy);
  gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);gl.depthMask(false);
  const pl=gl.getUniformLocation(PL,"ps");gl.uniform1f(pl,0);
  for(const L of lineSets){attr(PL,"p",L.pb,3);attr(PL,"a",L.ab,1);attr(PL,"s",L.sb,1);gl.drawArrays(gl.LINE_STRIP,0,L.n);}
  if($("#anim").checked){gl.uniform1f(pl,3.5*(window.devicePixelRatio||1));
   for(const L of lineSets){attr(PL,"p",L.pb,3);attr(PL,"a",L.ab,1);attr(PL,"s",L.sb,1);gl.drawArrays(gl.POINTS,0,L.n);}}
  off(PL,"a");off(PL,"s");gl.depthMask(true);gl.disable(gl.BLEND);}
 requestAnimationFrame(frame);}
setCase(0);requestAnimationFrame(frame);
</script></body></html>"""
