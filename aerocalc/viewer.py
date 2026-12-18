"""Интерактивный 3D-просмотрщик обтекания (самодостаточный HTML + WebGL, без внешних библиотек).

Показывает поверхность самолёта с картой давления Cp, анимированные линии тока, концевые вихри,
импортированные 3D-модели; позволяет загрузить дополнительную модель STL/OBJ прямо в браузере.
"""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import numpy as np

from .flow3d import flow_analysis

KIND_RU = {"wing": "крыло", "htail": "ГО", "vtail": "киль", "body": "фюзеляж/тело",
           "nacelle": "гондола", "store": "подвесной элемент", "visual": "3D-модель"}


def _b64(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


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
    pf = fm.aero.pf
    return {"title": ac.name, "ref": fm.ref, "warnings": flow["warnings"], "meshes": meshes, "cases": cases,
            "cp_range": [lo, hi],
            "info": {"S": pf.S, "b": pf.b, "mac": pf.mac, "airfoil": ac.wing.airfoil,
                     "certification": ac.operations.certification}}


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
const PALETTE={wing:[.78,.81,.86],htail:[.78,.81,.86],vtail:[.74,.77,.83],body:[.82,.84,.88],nacelle:[.66,.69,.75],store:[.86,.78,.55],visual:[.62,.78,.70]};
function normals(P,I){const N=new Float32Array(P.length);for(let f=0;f<I.length;f+=3){const a=I[f]*3,b=I[f+1]*3,c=I[f+2]*3;
 const u=[P[b]-P[a],P[b+1]-P[a+1],P[b+2]-P[a+2]],v=[P[c]-P[a],P[c+1]-P[a+1],P[c+2]-P[a+2]],n=cross(u,v);
 for(const k of [a,b,c]){N[k]+=n[0];N[k+1]+=n[1];N[k+2]+=n[2];}}return N;}
function edges(I){const set=new Set(),out=[];for(let f=0;f<I.length;f+=3)for(let e=0;e<3;e++){let a=I[f+e],b=I[f+(e+1)%3];if(a>b)[a,b]=[b,a];
 const k=a*4294967296+b;if(!set.has(k)){set.add(k);out.push(a,b);}}return new Uint32Array(out);}
const meshes=[];
function addMesh(m,P,I,cps){const o={name:m.name,kind:m.kind,kind_ru:m.kind_ru,visible:true,n:I.length,user:!!m.user};
 o.pb=buf(P);o.nb=buf(normals(P,I));o.ib=buf(I,gl.ELEMENT_ARRAY_BUFFER);o.P=P;o.I=I;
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
