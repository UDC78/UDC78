"""Каталог профилей (как airfoiltools.com): поиск и фильтр по толщине и кривизне, сортировка по
(Cl/Cd)max, Clmax, Cd min при выбранном Re, страница профиля с полярами при Re 50 000…1 000 000,
сравнение профилей, выбор профиля для крыла, интерактивный HTML-каталог (поляры считаются в браузере
той же нейросетью NeuralFoil, без интернета).
"""
from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

import numpy as np

from .airfoils import _db_raw, database, database_x, get_airfoil, search
from .neuralfoil import RE_SET, _net, viscous_polar

SORT_KEYS = {"ld": ("ld_max", True, "(Cl/Cd)max"), "clmax": ("cl_max", True, "Clmax"),
             "cdmin": ("cd_min", False, "Cd min"), "name": (None, False, "имя"),
             "thickness": ("thickness", True, "толщина")}


def _nearest_re(re: float) -> str:
    return f"{min(RE_SET, key=lambda r: abs(np.log(r / re))):.0f}"


def ranked(query: str = "", t_min=0.0, t_max=1.0, camber_min=-1.0, camber_max=1.0, re: float = 2e5,
           sort: str = "ld", limit: int = 30) -> list[dict]:
    """Поиск с ключевыми точками поляры (заранее рассчитаны для Re 50k, 100k, 200k, 500k, 1M)."""
    keys = _db_raw()["perf_keys"]
    rk = _nearest_re(re)
    rows = []
    for r in search(query, t_min, t_max, camber_min, camber_max, limit=0):
        perf = dict(zip(keys, database()[r["name"]]["perf"][rk]))
        rows.append({**r, **perf, "re": float(rk)})
    key, desc, _ = SORT_KEYS[sort]
    if key is not None:
        rows = sorted(rows, key=lambda r: r[key], reverse=desc)
    return rows[:limit] if limit else rows


def _img(fig) -> str:
    from .plots import plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=110)
    plt.close(fig)
    return f"<img src='data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}'/>"


_CSS = """body{font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;
color:#1d2433}h1{font-size:22px}h2{font-size:17px;margin-top:26px}table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:5px 8px;border-bottom:1px solid #e3e7ee;text-align:left}td.n{text-align:right;font-variant-numeric:tabular-nums}
th{background:#f4f6fa}img{max-width:100%}.note{color:#667;font-size:12px}a.btn{display:inline-block;padding:6px 12px;
border:1px solid #c9d2e0;border-radius:6px;text-decoration:none;color:#1d2433;margin-right:8px}code{background:#f4f6fa;padding:1px 4px}"""


def _page(title: str, body: str) -> str:
    return (f"<!DOCTYPE html><html lang='ru'><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
            f"<style>{_CSS}</style></head><body>{body}</body></html>")


def _keytable(pols) -> str:
    rows = "".join(
        f"<tr><td class='n'>{p['re']:,.0f}</td><td class='n'>{p['cl_max']:.3f}</td><td class='n'>{p['alpha_stall_deg']:.1f}</td>"
        f"<td class='n'>{p['ld_max']:.1f}</td><td class='n'>{p['alpha_ld_max_deg']:.1f}</td><td class='n'>{p['cl_at_ld_max']:.3f}</td>"
        f"<td class='n'>{p['cd_min']:.5f}</td><td class='n'>{p['alpha0_deg']:.2f}</td><td class='n'>{p['cm0']:.3f}</td>"
        f"<td class='n'>{p['min_confidence']:.2f}</td></tr>".replace(",", " ") for p in pols)
    return ("<table><tr><th>Re</th><th>Clmax</th><th>αкрит, °</th><th>(Cl/Cd)max</th><th>α при (Cl/Cd)max, °</th>"
            "<th>Cl при (Cl/Cd)max</th><th>Cd min</th><th>α0, °</th><th>Cm0</th><th>Мин. достоверность</th></tr>"
            + rows + "</table>")


def info(spec: str, res=RE_SET, n_crit: float = 9.0) -> dict:
    a = get_airfoil(spec)
    pols = []
    for re in res:
        p = viscous_polar(spec, re, n_crit=n_crit)
        p["label"] = f"Re = {re:,.0f}".replace(",", " ")
        pols.append(p)
    return {"airfoil": a, "properties": a.properties(), "polars": pols}


def info_html(spec: str, res=RE_SET, n_crit: float = 9.0) -> str:
    from .plots import airfoil_polars_fig
    d = info(spec, res, n_crit)
    a, pr = d["airfoil"], d["properties"]
    dat = base64.b64encode(a.dat_text(100).encode()).decode()
    csv = "re,alpha_deg,cl,cd,cm,cl_cd,xtr_upper,xtr_lower,confidence\n" + "".join(
        f"{p['re']:.0f},{al:.2f},{cl:.5f},{cd:.6f},{cm:.5f},{cl / cd:.2f},{xu:.3f},{xl:.3f},{cf:.3f}\n"
        for p in d["polars"] for al, cl, cd, cm, xu, xl, cf in
        zip(p["alpha_deg"], p["cl"], p["cd"], p["cm"], p["xtr_upper"], p["xtr_lower"], p["confidence"]))
    body = [f"<h1>{html.escape(a.name)} — {html.escape(a.title)}</h1>",
            f"<p><a class='btn' download='{html.escape(a.name)}.dat' href='data:text/plain;base64,{dat}'>Скачать .dat (Selig)</a>"
            f"<a class='btn' download='{html.escape(a.name)}_polars.csv' href='data:text/csv;base64,"
            f"{base64.b64encode(csv.encode()).decode()}'>Скачать поляры CSV</a></p>",
            "<table>"
            f"<tr><td>Максимальная толщина</td><td class='n'>{100 * pr['thickness']:.2f} % при {100 * pr['x_thickness']:.1f} % хорды</td></tr>"
            f"<tr><td>Максимальная кривизна</td><td class='n'>{100 * pr['camber']:.2f} % при {100 * pr['x_camber']:.1f} % хорды</td></tr>"
            f"<tr><td>Радиус носка / толщина задней кромки</td><td class='n'>{100 * pr['le_radius']:.2f} % / {100 * pr['te_thickness']:.2f} %</td></tr>"
            f"<tr><td>Источник</td><td>{ {'naca': 'формулы NACA', 'database': 'база UIUC', 'file': 'файл .dat'}.get(a.source, a.source)}</td></tr></table>",
            f"<h2>Поляры (Ncrit = {n_crit:g})</h2>", _keytable(d["polars"]),
            _img(airfoil_polars_fig([(a.name, a.x, a.yu, a.yl)], d["polars"], f"{a.name} — {a.title}")),
            f"<p>Для крыла: <code>aerocalc airfoil-use самолёт.json {html.escape(a.name)}</code> — задаёт профиль, "
            "толщину и Clmax профиля.</p>",
            "<p class='note'>Поляры — NeuralFoil (нейросеть, обученная на XFOIL; поляры airfoiltools.com тоже "
            "получены в XFOIL), точки с достоверностью &lt; 0.5 — вне области обучения. Координаты — база UIUC.</p>"]
    return _page(f"{a.name} — профиль", "".join(body))


def compare_html(specs, re: float = 2e5, n_crit: float = 9.0) -> str:
    from .plots import airfoil_polars_fig
    afs = [get_airfoil(s) for s in specs]
    pols = []
    for s, a in zip(specs, afs):
        p = viscous_polar(s, re, n_crit=n_crit)
        p["label"] = a.name
        pols.append(p)
    props = "".join(f"<tr><td>{html.escape(a.name)}</td><td>{html.escape(a.title)}</td>"
                    f"<td class='n'>{100 * a.properties()['thickness']:.2f}</td><td class='n'>{100 * a.properties()['camber']:.2f}</td></tr>"
                    for a in afs)
    body = [f"<h1>Сравнение профилей, Re = {re:,.0f}, Ncrit = {n_crit:g}</h1>".replace(",", " "),
            "<table><tr><th>Профиль</th><th>Описание</th><th>Толщина, %</th><th>Кривизна, %</th></tr>" + props + "</table>",
            "<h2>Ключевые точки</h2>",
            _keytable(pols).replace("<th>Re</th>", "<th>Профиль</th>").replace(
                "<td class='n'>", "<td class='n'>", 1),
            _img(airfoil_polars_fig([(a.name, a.x, a.yu, a.yl) for a in afs], pols, "Сравнение профилей"))]
    # первая колонка таблицы ключевых точек — имя профиля
    h = "".join(body)
    for p, a in zip(pols, afs):
        h = h.replace(f"<tr><td class='n'>{p['re']:,.0f}</td>".replace(",", " "), f"<tr><td>{html.escape(a.name)}</td>", 1)
    return _page("Сравнение профилей", h)


# ---------------------------------------------------------------------- интерактивный каталог
def _b64f32(a) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode()


def catalog_payload() -> dict:
    layers, dist = _net()
    x41 = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 41)))
    X = database_x()
    keys = _db_raw()["perf_keys"]
    afs = []
    for name, d in database().items():
        afs.append([name, d["title"], d["thickness"], d["x_thickness"], d["camber"], d["x_camber"], d["kp"],
                    [round(float(v), 4) for v in np.interp(x41, X, d["yu"])],
                    [round(float(v), 4) for v in np.interp(x41, X, d["yl"])],
                    {k: v for k, v in d["perf"].items()}])
    return {"x41": [round(float(v), 5) for v in x41], "res": [float(r) for r in RE_SET], "perf_keys": keys,
            "layers": [{"w": _b64f32(w), "b": _b64f32(b), "r": int(w.shape[0]), "c": int(w.shape[1])} for w, b in layers],
            "mean": dist["mean_inputs_scaled"].tolist(), "icov": _b64f32(dist["inv_cov_inputs_scaled"]),
            "airfoils": afs}


def catalog_html() -> str:
    data = json.dumps(catalog_payload(), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return _CATALOG.replace("__DATA__", data)


def write(path, text: str) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return str(p)


_CATALOG = r"""<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Каталог профилей — AeroCalc</title><style>
*{box-sizing:border-box}body{margin:0;font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;color:#1d2433;background:#f6f8fb;font-size:13px}
header{background:#1d2a44;color:#fff;padding:10px 16px;display:flex;gap:16px;align-items:baseline}header h1{font-size:17px;margin:0}
header span{color:#a9b6cc;font-size:12px}#wrap{display:grid;grid-template-columns:430px 1fr;height:calc(100vh - 44px)}
#left{border-right:1px solid #dde3ec;display:flex;flex-direction:column;background:#fff}#filters{padding:10px;border-bottom:1px solid #e6eaf1;display:grid;grid-template-columns:auto 1fr 1fr;gap:6px 8px;align-items:center}
#filters input,#filters select{width:100%;padding:4px 6px;border:1px solid #c9d2e0;border-radius:5px;font-size:12px}
#list{overflow:auto;flex:1}table{border-collapse:collapse;width:100%}th,td{padding:4px 6px;border-bottom:1px solid #eef1f6;text-align:left;white-space:nowrap}
th{position:sticky;top:0;background:#f4f6fa;cursor:pointer;font-size:12px}td.n{text-align:right;font-variant-numeric:tabular-nums}
tr.r:hover{background:#eef4ff;cursor:pointer}tr.sel{background:#dce8ff}#right{overflow:auto;padding:14px 18px}
h2{font-size:18px;margin:0 0 4px}.sub{color:#667;margin-bottom:10px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}
canvas{background:#fff;border:1px solid #e1e6ee;border-radius:6px;width:100%}button{padding:5px 10px;border:1px solid #c9d2e0;background:#fff;border-radius:5px;cursor:pointer;font-size:12px}
button:hover{background:#eef3fb}.kv td{border:none;padding:2px 10px 2px 0}.chips span{display:inline-block;background:#e8eefb;border-radius:12px;padding:2px 8px;margin:2px;font-size:12px}
.note{color:#778;font-size:11px;margin-top:8px}code{background:#eef1f6;padding:1px 4px;border-radius:3px}
</style></head><body>
<header><h1>Каталог профилей</h1><span>база UIUC · поляры NeuralFoil (≈ XFOIL) считаются в браузере · AeroCalc</span></header>
<div id="wrap"><div id="left"><div id="filters">
<span>Поиск</span><input id="q" placeholder="имя или описание: naca 23, clark, eppler, s1223" style="grid-column:2/4">
<span>Толщина, %</span><input id="tmin" type="number" value="0" step="0.5"><input id="tmax" type="number" value="100" step="0.5">
<span>Кривизна, %</span><input id="cmin" type="number" value="-10" step="0.5"><input id="cmax" type="number" value="20" step="0.5">
<span>Re</span><select id="re"></select><select id="sort"><option value="ld">по (Cl/Cd)max</option><option value="cl">по Clmax</option><option value="cd">по Cd min</option><option value="name">по имени</option><option value="t">по толщине</option></select>
</div><div id="list"></div></div>
<div id="right"><div id="detail"></div><div id="cmp"></div></div></div>
<script>
const D=__DATA__;
const $=s=>document.querySelector(s);
function f32(b){const s=atob(b),u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);return new Float32Array(u.buffer);}
const L=D.layers.map(l=>({w:f32(l.w),b:f32(l.b),r:l.r,c:l.c})),MEAN=D.mean,ICOV=f32(D.icov),NIN=MEAN.length;
function fwd(x){let h=x;for(let k=0;k<L.length;k++){const l=L[k],o=new Float64Array(l.r);
 for(let i=0;i<l.r;i++){let s=l.b[i];const off=i*l.c;for(let j=0;j<l.c;j++)s+=l.w[off+j]*h[j];o[i]=k<L.length-1?s/(1+Math.exp(-Math.max(-500,Math.min(500,s)))):s;}h=o;}
 let md=0;const d=x.map((v,i)=>v-MEAN[i]);for(let i=0;i<NIN;i++){let s=0;for(let j=0;j<NIN;j++)s+=d[j]*ICOV[j*NIN+i];md+=s*d[i];}
 h[0]-=md/(2*NIN);return h;}
function aero(kp,al,re,nc){const a=al*Math.PI/180;
 const x=[...kp.slice(0,8),...kp.slice(8,16),kp[16],kp[17]*50,Math.sin(2*a),Math.cos(a),1-Math.cos(a)**2,(Math.log(re)-12.5)/3.5,(nc-9)/4.5,1,1];
 const xf=x.slice();for(let i=0;i<8;i++){xf[i]=-x[8+i];xf[8+i]=-x[i];}xf[16]=-x[16];xf[18]=-x[18];
 const y=fwd(x),yf=fwd(xf);const m=i=>(y[i]+(i==1||i==3?-yf[i]:yf[i]))/2;
 return{cl:m(1)/2,cd:Math.exp((m(2)-2)*2),cm:m(3)/20,conf:1/(1+Math.exp(-m(0)))};}
function polar(kp,re,nc){const r={al:[],cl:[],cd:[],cm:[],ld:[],conf:[]};for(let al=-10;al<=20.001;al+=0.5){const o=aero(kp,al,re,nc);
 r.al.push(al);r.cl.push(o.cl);r.cd.push(o.cd);r.cm.push(o.cm);r.ld.push(o.cl/o.cd);r.conf.push(o.conf);}return r;}
const AF=D.airfoils.map(a=>({name:a[0],title:a[1],t:a[2],xt:a[3],c:a[4],xc:a[5],kp:a[6],yu:a[7],yl:a[8],perf:a[9]}));
const PK=D.perf_keys;D.res.forEach(r=>{const o=document.createElement("option");o.value=r;o.textContent=r.toLocaleString("ru");$("#re").appendChild(o);});
$("#re").value=200000;let SEL=null,CMP=[];
function pf(a,re){const v=a.perf[String(Math.round(re))];const o={};PK.forEach((k,i)=>o[k]=v[i]);return o;}
function render(){const q=$("#q").value.trim().toLowerCase(),re=+$("#re").value,so=$("#sort").value;
 const t0=+$("#tmin").value/100,t1=+$("#tmax").value/100,c0=+$("#cmin").value/100,c1=+$("#cmax").value/100;
 const ws=q.split(/\s+/).filter(Boolean),qk=q.replace(/[\s_\-]+/g,"");
 let rows=AF.filter(a=>{const h=(a.name+" "+a.title).toLowerCase();return(!q||h.replace(/[\s_\-]+/g,"").includes(qk)||ws.every(w=>h.includes(w)))&&a.t>=t0&&a.t<=t1&&a.c>=c0&&a.c<=c1;});
 rows=rows.map(a=>({a,p:pf(a,re)}));
 const key={ld:"ld_max",cl:"cl_max",cd:"cd_min"}[so];
 if(key){rows.sort((x,y)=>so==="cd"?x.p[key]-y.p[key]:y.p[key]-x.p[key]);}
 else if(so==="t")rows.sort((x,y)=>y.a.t-x.a.t);else rows.sort((x,y)=>x.a.name.localeCompare(y.a.name));
 let h=`<table><tr><th>Профиль</th><th>t, %</th><th>f, %</th><th>(Cl/Cd)max</th><th>Clmax</th><th>Cd min</th></tr>`;
 rows.slice(0,400).forEach(({a,p})=>{h+=`<tr class="r${SEL===a?" sel":""}" data-n="${a.name}" title="${a.title.replace(/"/g,"")}"><td>${a.name}</td><td class="n">${(100*a.t).toFixed(1)}</td><td class="n">${(100*a.c).toFixed(1)}</td><td class="n">${p.ld_max.toFixed(0)}</td><td class="n">${p.cl_max.toFixed(2)}</td><td class="n">${p.cd_min.toFixed(4)}</td></tr>`;});
 h+=`</table><div class="note" style="padding:6px">Найдено: ${rows.length}${rows.length>400?" (показаны первые 400)":""}. Характеристики — при Re ${re.toLocaleString("ru")}, Ncrit 9.</div>`;
 $("#list").innerHTML=h;document.querySelectorAll("tr.r").forEach(tr=>tr.onclick=()=>{SEL=AF.find(a=>a.name===tr.dataset.n);render();detail();});}
const COL=["#2a6fdb","#e8743b","#19a979","#945ecf","#ed4a7b","#13a4b4"];
function chart(cv,series,xl,yl,opt={}){const dpr=window.devicePixelRatio||1,W=cv.clientWidth,H=opt.h||260;cv.width=W*dpr;cv.height=H*dpr;cv.style.height=H+"px";
 const g=cv.getContext("2d");g.scale(dpr,dpr);g.font="11px sans-serif";let x0=1e9,x1=-1e9,y0=1e9,y1=-1e9;
 series.forEach(s=>s.x.forEach((v,i)=>{const y=s.y[i];if(!isFinite(v)||!isFinite(y))return;if(opt.xmax!=null&&v>opt.xmax)return;x0=Math.min(x0,v);x1=Math.max(x1,v);y0=Math.min(y0,y);y1=Math.max(y1,y);}));
 if(y1-y0<1e-9){y0-=1;y1+=1;}const pl=46,pr=10,pt=10,pb=30;
 if(opt.equal){const sx=Math.min((W-pl-pr)/(x1-x0),(H-pt-pb)/(y1-y0)),xm=(x0+x1)/2,ym=(y0+y1)/2,xs=(W-pl-pr)/sx,ys=(H-pt-pb)/sx;
  x0=xm-xs/2;x1=xm+xs/2;y0=ym-ys/2;y1=ym+ys/2;}
 const X=v=>pl+(v-x0)/(x1-x0)*(W-pl-pr),Y=v=>H-pb-(v-y0)/(y1-y0)*(H-pt-pb);
 g.strokeStyle="#e5e9f0";g.fillStyle="#667";for(let k=0;k<=5;k++){const xv=x0+(x1-x0)*k/5,yv=y0+(y1-y0)*k/5;
  g.beginPath();g.moveTo(X(xv),pt);g.lineTo(X(xv),H-pb);g.stroke();g.beginPath();g.moveTo(pl,Y(yv));g.lineTo(W-pr,Y(yv));g.stroke();
  g.fillText(+xv.toPrecision(3),X(xv)-10,H-pb+13);g.fillText(+yv.toPrecision(3),4,Y(yv)+4);}
 g.fillText(xl,W/2-10,H-4);g.save();g.translate(11,pt+40);g.rotate(-Math.PI/2);g.restore();g.fillText(yl,pl+4,pt+10);
 series.forEach((s,k)=>{g.strokeStyle=s.color||COL[k%COL.length];g.lineWidth=s.w||1.5;g.setLineDash(s.dash||[]);g.beginPath();let st=false;
  s.x.forEach((v,i)=>{const y=s.y[i];if(!isFinite(v)||!isFinite(y)||(opt.xmax!=null&&v>opt.xmax)){st=false;return;}if(!st){g.moveTo(X(v),Y(y));st=true;}else g.lineTo(X(v),Y(y));});g.stroke();});
 g.setLineDash([]);let ly=pt+4;series.forEach((s,k)=>{if(!s.label)return;g.fillStyle=s.color||COL[k%COL.length];g.fillRect(W-pr-150,ly,10,3);g.fillStyle="#334";g.fillText(s.label,W-pr-136,ly+5);ly+=14;});}
function shapeSeries(a,col){const x=D.x41;return[{x,y:a.yu,color:col,label:a.name},{x,y:a.yl,color:col},{x,y:a.yu.map((v,i)=>(v+a.yl[i])/2),color:col,dash:[4,3],w:1}];}
function dat(a){const kp=a.kp,n=81,x=[...Array(n)].map((_,i)=>0.5*(1-Math.cos(Math.PI*i/(n-1)))),C=x.map(v=>Math.sqrt(v)*(1-v));
 const B=(w,v)=>{let s=0;for(let i=0;i<8;i++){let c=1;for(let j=0;j<i;j++)c=c*(7-j)/(j+1);s+=w[i]*c*v**i*(1-v)**(7-i);}return s;};
 const yu=x.map((v,i)=>C[i]*B(kp.slice(0,8),v)+v*kp[17]/2+kp[16]*v*(1-v)**8.5),yl=x.map((v,i)=>C[i]*B(kp.slice(8,16),v)-v*kp[17]/2+kp[16]*v*(1-v)**8.5);
 let s=a.name+"\n";for(let i=n-1;i>=0;i--)s+=x[i].toFixed(6)+" "+yu[i].toFixed(6)+"\n";for(let i=1;i<n;i++)s+=x[i].toFixed(6)+" "+yl[i].toFixed(6)+"\n";return s;}
function detail(){const a=SEL;if(!a)return;const nc=9;const pols=D.res.map(re=>({re,p:polar(a.kp,re,nc)}));
 let h=`<h2>${a.name}</h2><div class="sub">${a.title}</div><table class="kv"><tr><td>Толщина</td><td><b>${(100*a.t).toFixed(2)} %</b> при ${(100*a.xt).toFixed(1)} % хорды</td><td>Кривизна</td><td><b>${(100*a.c).toFixed(2)} %</b> при ${(100*a.xc).toFixed(1)} % хорды</td></tr></table>
 <div style="margin:8px 0"><button id="addc">Добавить к сравнению</button> <button id="dl">Скачать .dat</button> <span class="note">Для крыла: <code>aerocalc airfoil-use самолёт.json ${a.name}</code> <button id="cp">Копировать</button></span></div>
 <canvas id="cs"></canvas><div class="grid" style="margin-top:10px"><canvas id="c1"></canvas><canvas id="c2"></canvas><canvas id="c3"></canvas><canvas id="c4"></canvas></div>
 <table style="margin-top:10px"><tr><th>Re</th><th>Clmax</th><th>αкрит, °</th><th>(Cl/Cd)max</th><th>α, °</th><th>Cd min</th><th>Мин. достоверность</th></tr>`;
 pols.forEach(({re,p})=>{const i=p.cl.indexOf(Math.max(...p.cl.filter((_,k)=>p.al[k]>=-2))),j=p.ld.indexOf(Math.max(...p.ld));h+=`<tr><td>${re.toLocaleString("ru")}</td><td class="n">${p.cl[i].toFixed(3)}</td><td class="n">${p.al[i].toFixed(1)}</td><td class="n">${p.ld[j].toFixed(1)}</td><td class="n">${p.al[j].toFixed(1)}</td><td class="n">${Math.min(...p.cd).toFixed(5)}</td><td class="n">${Math.min(...p.conf).toFixed(2)}</td></tr>`;});
 h+=`</table><div class="note">Поляры — NeuralFoil (нейросеть, обученная на XFOIL), Ncrit = 9, считаются в браузере. Достоверность &lt; 0.5 — точка вне области обучения.</div>`;
 $("#detail").innerHTML=h;chart($("#cs"),shapeSeries(a,COL[0]),"x/c","y/c",{equal:true,h:190});
 const S=k=>pols.map(({re,p},i)=>({x:k==="cd"?p.cd:p.al,y:p[k==="cd"?"cl":k],label:"Re "+re.toLocaleString("ru")}));
 chart($("#c1"),S("cl"),"α, °","Cl");chart($("#c2"),S("cd"),"Cd","Cl",{xmax:0.06});chart($("#c3"),S("ld"),"α, °","Cl/Cd");chart($("#c4"),S("cm"),"α, °","Cm ¼");
 $("#addc").onclick=()=>{if(!CMP.includes(a)&&CMP.length<6)CMP.push(a);compare();};
 $("#cp").onclick=()=>navigator.clipboard&&navigator.clipboard.writeText(`aerocalc airfoil-use самолёт.json ${a.name}`);
 $("#dl").onclick=()=>{const b=new Blob([dat(a)],{type:"text/plain"}),u=URL.createObjectURL(b),e=document.createElement("a");e.href=u;e.download=a.name+".dat";e.click();setTimeout(()=>URL.revokeObjectURL(u),1000);};}
function compare(){if(!CMP.length){$("#cmp").innerHTML="";return;}const re=+$("#re").value;
 let h=`<h2 style="margin-top:22px">Сравнение при Re ${re.toLocaleString("ru")}</h2><div class="chips">${CMP.map((a,i)=>`<span style="color:${COL[i]}">${a.name} <a href="#" data-i="${i}">✕</a></span>`).join("")}</div>
 <canvas id="ks"></canvas><div class="grid" style="margin-top:10px"><canvas id="k1"></canvas><canvas id="k2"></canvas><canvas id="k3"></canvas><canvas id="k4"></canvas></div>`;
 $("#cmp").innerHTML=h;const P=CMP.map(a=>polar(a.kp,re,9));
 chart($("#ks"),CMP.flatMap((a,i)=>shapeSeries(a,COL[i]).slice(0,2)),"x/c","y/c",{equal:true,h:170});
 const S=k=>P.map((p,i)=>({x:k==="cd"?p.cd:p.al,y:p[k==="cd"?"cl":k],label:CMP[i].name,color:COL[i]}));
 chart($("#k1"),S("cl"),"α, °","Cl");chart($("#k2"),S("cd"),"Cd","Cl",{xmax:0.06});chart($("#k3"),S("ld"),"α, °","Cl/Cd");chart($("#k4"),S("cm"),"α, °","Cm ¼");
 document.querySelectorAll("#cmp .chips a").forEach(e=>e.onclick=ev=>{ev.preventDefault();CMP.splice(+e.dataset.i,1);compare();});}
["#q","#tmin","#tmax","#cmin","#cmax"].forEach(s=>$(s).oninput=render);$("#re").onchange=()=>{render();compare();};$("#sort").onchange=render;
render();SEL=AF.find(a=>a.name==="clarky")||AF[0];render();detail();
</script></body></html>"""
