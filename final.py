"""
final.py
The one state of a viewer: the final viewer. Shared by make_html.py (originals, from the reduced .h5 files) and
make_inbetween*.py (in-betweens, from the final viewers of the originals); there is no other kind of viewer file.
  temperature  3D Gaussian, SIGMA cells, reaching RADIUS cells in every direction, on the cell-centre values (log10), each
               block at its own cell size with its neighbours' cells around it (any size). This smoothed temperature is the
               only temperature: make_inbetween*.py interpolates it as it is (it is not smoothed again).
  density      as it is.
  lrat         the lrat field's codes as they are (the only lrat), drawn only as strands (no surface): one strand starts in
               every cell above the lrat layer LRAT_MIN, runs along the structure's long direction (the direction lrat
               changes least, from the structure tensor of the lrat field: gradient over GRAD_SIGMA cells, averaged over
               TENSOR_SIGMA cells), STEP cells per step, at most MAX_STEPS steps each way, and stops where lrat drops below
               the layer. Every point keeps its own cell's value. At most MAX_STRANDS (a fixed random choice of the seeds).
               The codes and the strands are UNSUPPRESSED. The lrat rule (seed T, radius) is applied live in the viewer: each
               point carries mc, for radius 1..RADIUS_MAX cells the lowest seed temperature code within that radius (seed_minima),
               and the page hides a point iff its code for the radius is below the seed threshold (the rule, exact for any seed T).
               After LRAT_LAST_FILE (an original's number; an in-between: its gap's first original) the lrat field is
               removed: its codes all 0, no strands, the mark NOLRAT in the head.
  settings     DEF from SETTINGS.json (layers, colours, look, camera, render scale, strand settings), colorbars fixed from
               its colorbar_min / colorbar_max; every final viewer also reads viewer_settings.js next to it (write_settings),
               so a settings change needs only `make_html.py SETTINGS.json --settings`.
The page is the template with: the lrat surface removed, the strands drawn after every frame (dimmed behind the first
opaque shell; and, with plume_occlusion, by the opacity of the plume material more than own_depth km in front of them,
read from the plume record RZ the marcher writes), a strand settings panel (with the live lrat rule inputs and "Show suppressed strands"), and "Save settings" writing every setting of the page
(settings.json, see viewer_template_gpu.html); the keys it has no control for are carried through. The mark FINAL is in its head.
A file with MARK (any version: v5, v6, v7, with or without NOLRAT) in its head is final: done, never made again.
The in-place update (lrat_rule_page, make_html.py --lrat-rule) turns a v6 viewer into the v7 data: its lrat codes and strands
redone from the reduced files; a v7 viewer (LRAT_STRANDS_MARK) is left alone.
"""
import base64, json, mmap, os, re, zlib
import numpy as np, h5py
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

FINAL = '<meta name="final" content="gauss-temp, lrat strands v7">'   # in every final viewer (v7: unsuppressed lrat, the live rule; v6: lrat > 1, up to LRAT_LAST_FILE)
LRAT_STRANDS_MARK = '<meta name="lrat_strands" content="unsuppressed, live rule">'   # a viewer whose strands carry the rule's minima (mc)
NOLRAT = '<meta name="lrat" content="removed">'   # in the head of a final viewer whose lrat was removed
MAX_STRANDS = 200000                   # at most this many strands per file (a fixed random choice of the seeds; every cell still
                                       # shapes the directions). Only files after ~163 have more lrat > 1 cells (up to 11 million
                                       # at 230): uncapped such a file is ~9 GB, which no browser opens. None = no cap.
LRAT_LAST_FILE = 165                   # lrat only up to this original (and its in-betweens); later: removed (codes 0, no strands)
LRAT_MIN = 1.0                         # strands where lrat is above this (strictly: cells at exactly 1 are left out)
# the lrat rule's parameters: settings.json "lrat_rule" (set_lrat_rule; these are the defaults when the block is missing)
SEED_T = 1e9                           # a lrat cell (> LRAT_MIN) whose temperature is below this is a SEED ...
SEED_RADIUS_CELLS = 6                  # ... and every lrat cell within this many cells (of the seed's own cell size) of a seed,
                                       # in every direction, is set to no value (before the strands are drawn)


def set_lrat_rule(settings):
    """the rule's parameters from a settings dict (its "lrat_rule" block: seed_T, radius_cells); defaults when missing"""
    global SEED_T, SEED_RADIUS_CELLS
    b = (settings or {}).get("lrat_rule", {})
    SEED_T, SEED_RADIUS_CELLS = float(b.get("seed_T", 1e9)), float(b.get("radius_cells", 6))


def rule_mark():
    """the head mark of a viewer made with the rule, with the parameters used: seedT=1e9 r=6"""
    num = lambda x: f"{x:g}".replace("e+0", "e").replace("e+", "e")
    return f'<meta name="lrat_rule" content="seedT={num(SEED_T)} r={num(SEED_RADIUS_CELLS)}">'
TEMPLATE = "viewer_template_gpu.html"
SIGMA = 1.0                            # temperature Gaussian (cells)
RADIUS = 2                             # cells it reaches in every direction
GRAD_SIGMA, TENSOR_SIGMA = 1.0, 1.5    # strand direction: gradient scale, averaging scale (cells)
STEP, MAX_STEPS = 0.5, 24              # strands: step (cells), most steps each way
ZLEVEL = 6
BATCH = 64                             # blocks processed together (memory per batch ~ BATCH x 2 MB)
SEEDS = 10000                          # strands traced together
MARK = '<meta name="final"'            # any final viewer (FINAL, or the v5 mark of older final files)
STREAM = 1 << 22                       # bytes copied at a time


class Fatal(Exception):
    """an error that stops the whole run (make_inbetween*.py: through its abort hook), not only the item"""


class NotFinite(Fatal):
    """a value that would be written is not finite (NaN / inf): the run stops, nothing written (never a broken viewer)"""

UI = r"""<div id="strandsP"><h4>lrat strands</h4>
<canvas id="s_bar" width="250" height="14" style="display:block;width:250px;height:14px;margin:6px 0 1px;border:1px solid #556"></canvas>
<div style="display:flex;justify-content:space-between;font-size:11px"><span id="s_b0"></span><span id="s_b1"></span><span id="s_b2"></span></div>
<label>Show <input type="checkbox" id="s_on" style="float:right"></label>
<label>Colormap <select id="s_cm" style="float:right"></select></label>
<label>Colour from lrat <span id="s_lov"></span><input id="s_lo" type="range" step="0.0005"></label>
<label>Colour to lrat <span id="s_hiv"></span><input id="s_hi" type="range" step="0.0005"></label>
<label>Colour ramp (gamma) <span id="s_gv"></span><input id="s_g" type="range" min="0.1" max="3" step="0.05"></label>
<label>Brightness <span id="s_brv"></span><input id="s_br" type="range" min="0.02" max="2" step="0.01"></label>
<label>Brighter with value (0 none, 1 full) <span id="s_bvv"></span><input id="s_bv" type="range" min="0" max="1" step="0.05"></label>
<label>Glow (lines add up; off: solid lines) <input type="checkbox" id="s_gl" style="float:right"></label>
<label>Line width (px) <span id="s_wv"></span><input id="s_w" type="range" min="0.5" max="6" step="0.25"></label>
<label>Behind a shell (0 hidden, 1 as in front) <span id="s_bhv"></span><input id="s_bh" type="range" min="0" max="1" step="0.05"></label>
<label>Own flame depth (km: plume material this near in front is the strand's own flame) <input id="s_od" type="number" min="0" step="any" style="float:right;width:90px"></label>
<label>Hidden by plumes in front (0 off, 1 full) <span id="s_pov"></span><input id="s_po" type="range" min="0" max="1" step="0.05"></label>
<label>Show from lrat <span id="s_mv"></span><input id="s_m" type="range" step="0.0005"></label>
<label>Strands drawn <span id="s_fv"></span><input id="s_f" type="range" min="0.02" max="1" step="0.01"></label>
<label>Two colours: lowest <input id="s_c0" type="color" style="float:right;width:60px;height:20px;border:none;background:none;padding:0"></label>
<label>Two colours: highest <input id="s_c1" type="color" style="float:right;width:60px;height:20px;border:none;background:none;padding:0"></label>
<h4 style="margin-top:8px">lrat rule (strands' seeds)</h4>
<label style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin:4px 0"><span>Seed temperature (K): lrat colder than this is a seed</span><input id="s_rt" type="number" min="0" step="any" style="width:110px"></label>
<label style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin:4px 0"><span>Radius around each seed (cells, 1 to 12)</span><input id="s_rr" type="number" min="1" max="12" step="1" style="width:110px"></label>
<label style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin:4px 0"><span>Show suppressed strands (dim red)</span><input type="checkbox" id="s_sup"></label>
<div id="s_rst" style="font-size:11px;color:#9ab"></div>
<div style="font-size:11px;color:#9ab">applied live (no rebuild): the strand points inside the rule are hidden</div>
<div id="s_rmade" style="font-size:11px;color:#9ab"></div></div>
<script>(()=>{const S=__S__,CMN=__CMN__,$s=id=>document.getElementById(id);let PRG=null,VAO=null,N=0,U={},BK='',WRAP=0;
document.getElementById('ui').appendChild($s('strandsP'));   // with the other fields' settings (left panel)
const LS=Object.assign({show:true,brightness:0.2,width_px:1.5,behind_shell:0.3,color_low:'#1a5fb4',color_high:'#8cf2ff',min_lrat:null,fraction:1,
 cmap:'two colours',c_lo:null,c_hi:null,gamma:0.6,value_brightness:0.5,glow:true,show_suppressed:false,own_depth:30,plume_occlusion:0},__LS__,(window.VIEWER_SETTINGS||{}).lrat_strands||{});
if(LS.min_lrat==null)LS.min_lrat=S.th;if(LS.c_lo==null)LS.c_lo=S.th;if(LS.c_hi==null)LS.c_hi=S.vmax;
const hex=c=>[1,3,5].map(i=>parseInt(c.slice(i,i+2),16)/255);
for(const id of ['s_m','s_lo','s_hi']){$s(id).min=S.th;$s(id).max=Math.max(S.vmax,S.th+1e-3)}
$s('s_cm').innerHTML=['two colours',...CMN].map(n=>`<option>${n}</option>`).join('');
const fmt=x=>Math.pow(10,x).toPrecision(4);
// colour of a value in [0,1] exactly as the shader does it (for the colorbar)
const anchors=()=>LS.cmap=='two colours'?[hex(LS.color_low).map(v=>v*255),hex(LS.color_high).map(v=>v*255)]:(typeof CM!=='undefined'&&CM[LS.cmap])||[[0,0,0],[255,255,255]];
const colOf=(t,an)=>{const x=Math.pow(t,LS.gamma)*(an.length-1),i=Math.min(Math.floor(x),an.length-2),f=x-i;return an[i].map((v,k)=>v+(an[i+1][k]-v)*f)};
// a colorbar next to the temperature and density ones (top = highest), with its values
function vbar(){const box=$s('bars');if(!box)return;let b=$s('s_vbar');if(!b){b=document.createElement('div');b.id='s_vbar';b.className='bar';b.style.flex='0 0 64px';
  b.onclick=()=>$s('strandsP').scrollIntoView({behavior:'smooth'})}box.appendChild(b);
 const th=(typeof TH!=='undefined'?TH:330),an=anchors();b.classList.toggle('off',!LS.show);
 b.innerHTML=`<div class="n">lrat strands</div><div class="track"><canvas width="14" height="${th}"></canvas>`+[1,0.75,0.5,0.25,0].map(t=>`<div class="tick" style="top:${(1-t)*100}%">${fmt(LS.c_lo+t*(LS.c_hi-LS.c_lo))}</div>`).join('')+`</div>`;
 const g=b.querySelector('canvas').getContext('2d');for(let y=0;y<th;y++){const v=colOf(1-y/(th-1),an);g.fillStyle=`rgb(${v.map(Math.round).join(',')})`;g.fillRect(0,y,14,1)}}
function bar(){const k=JSON.stringify([LS.cmap,LS.c_lo,LS.c_hi,LS.gamma,LS.color_low,LS.color_high,LS.show,typeof CM]);if(k==BK)return;BK=k;if(WRAP)vbar();
 const c=$s('s_bar'),g=c.getContext('2d'),an=anchors();for(let x=0;x<c.width;x++){const v=colOf(x/(c.width-1),an);g.fillStyle=`rgb(${v.map(Math.round).join(',')})`;g.fillRect(x,0,1,c.height)}
 $s('s_b0').textContent=fmt(LS.c_lo);$s('s_b1').textContent=fmt((LS.c_lo+LS.c_hi)/2);$s('s_b2').textContent=fmt(LS.c_hi)}
const put=()=>{$s('s_on').checked=LS.show;$s('s_cm').value=LS.cmap;$s('s_lo').value=LS.c_lo;$s('s_hi').value=LS.c_hi;$s('s_g').value=LS.gamma;$s('s_br').value=LS.brightness;
 $s('s_bv').value=LS.value_brightness;$s('s_gl').checked=LS.glow;$s('s_w').value=LS.width_px;$s('s_bh').value=LS.behind_shell;$s('s_m').value=LS.min_lrat;$s('s_f').value=LS.fraction;
 $s('s_c0').value=LS.color_low;$s('s_c1').value=LS.color_high;$s('s_sup').checked=LS.show_suppressed;$s('s_od').value=LS.own_depth;$s('s_po').value=LS.plume_occlusion;lab()};
const lab=()=>{$s('s_brv').textContent=(+LS.brightness).toFixed(2);$s('s_wv').textContent=(+LS.width_px).toFixed(2);$s('s_bhv').textContent=(+LS.behind_shell).toFixed(2);
 $s('s_mv').textContent=fmt(LS.min_lrat);$s('s_fv').textContent=Math.round(100*LS.fraction)+' %';$s('s_lov').textContent=fmt(LS.c_lo);$s('s_hiv').textContent=fmt(LS.c_hi);
 $s('s_gv').textContent=(+LS.gamma).toFixed(2);$s('s_bvv').textContent=(+LS.value_brightness).toFixed(2);$s('s_pov').textContent=(+LS.plume_occlusion).toFixed(2);bar()};
window.strandSettings=()=>({...LS});
// (for tests) the points hidden by the live rule now (indices, in the order of the strands) and the rule applied
window.strandHiddenList=()=>{const o=[];if(HP)for(let p=0;p<NPT;p++)if(HP[p])o.push(p);return o};window.strandRule=()=>APPLIED;
// load: the saved lrat_strands (a settings file) put in the panel; keys the panel does not have are left out
window.strandLoad=o=>{for(const k of Object.keys(LS))if(o[k]!=null)LS[k]=o[k];BK='';put();if(typeof dirty!=='undefined')dirty=true};
{const m=document.querySelector('meta[name="lrat_rule"]');$s('s_rmade').textContent=m?'viewer made with: '+m.content:'viewer made with: (no lrat_rule mark)'}
for(const [id,k,num] of [['s_on','show',2],['s_gl','glow',2],['s_cm','cmap',0],['s_lo','c_lo',1],['s_hi','c_hi',1],['s_g','gamma',1],['s_br','brightness',1],['s_bv','value_brightness',1],
 ['s_w','width_px',1],['s_bh','behind_shell',1],['s_m','min_lrat',1],['s_f','fraction',1],['s_c0','color_low',0],['s_c1','color_high',0],['s_sup','show_suppressed',2],['s_od','own_depth',1],['s_po','plume_occlusion',1]])
 $s(id).oninput=$s(id).onchange=()=>{LS[k]=num==2?$s(id).checked:num?+$s(id).value:$s(id).value;lab();if(typeof dirty!=='undefined')dirty=true};
put();
for(const id of ['s_rt','s_rr'])$s(id).oninput=$s(id).onchange=()=>{if(typeof dirty!=='undefined')dirty=true};
let MCP=null,MCS=0,HP=null,HDA=null,HDB=null,SEG=null,SEGN=0,NPT=0,APPLIED=null,NHID=0;
// the live rule: a point is hidden at radius r iff its stored minimum seed code for r (mc) is below Q (the first code whose value is >= log10 of the seed T)
function decodeMC(){MCS=1;if(!S.mc){MCP=new Uint16Array(0);return}const a=atob(S.mc),u=new Uint8Array(a.length);for(let i=0;i<a.length;i++)u[i]=a.charCodeAt(i);
 unz(u).then(r=>{MCP=new Uint16Array(r.buffer,r.byteOffset,r.byteLength>>1)})}
const qcode=seedT=>{const lg=Math.log10(seedT),lo=S.tr[0],hi=S.tr[1],val=q=>lo+(q-1)/65534*(hi-lo);
 if(!(val(65535)>=lg))return 65535;let a=1,b=65535;while(a<b){const m=(a+b)>>1;if(val(m)>=lg)b=m;else a=m+1}return a};
const readRule=()=>{const a=$s('s_rt'),b=$s('s_rr');const seedT=a?+a.value:NaN,r=b?+b.value:NaN;
 const ok=Number.isFinite(seedT)&&seedT>0&&Number.isInteger(r)&&r>=1&&r<=12;
 if(!ok&&a&&b){const e=$s('s_rst');if(e)e.textContent=`not applied: seed T must be > 0 K and the radius a whole number 1 to 12 (now ${a.value} K, ${b.value})`}
 return {seedT,r,ok}};
function applyRule(R){if(!MCP||!PRG)return;APPLIED={seedT:R.seedT,r:R.r};   // (set first: a viewer without minima is not tried again every frame)
 if(!S.tr||MCP.length!==NPT*12){const e=$s('s_rst');if(e)e.textContent='this viewer has no live-rule data: all strands shown as built (make_html.py settings.json --lrat-rule adds it)';return}
 const Q=qcode(R.seedT),k=R.r-1;
 let nh=0;for(let p=0;p<NPT;p++){const h=MCP[p*12+k]<Q?1:0;HP[p]=h;nh+=h}
 for(let s=0;s<SEGN;s++){const h=HP[SEG[2*s]]|HP[SEG[2*s+1]];for(let j=0;j<6;j++)HDA[s*6+j]=h}
 gl.bindBuffer(gl.ARRAY_BUFFER,HDB);gl.bufferSubData(gl.ARRAY_BUFFER,0,HDA);
 APPLIED={seedT:R.seedT,r:R.r};NHID=nh;$s('s_rst').textContent=`hidden now: ${nh.toLocaleString()} of ${NPT.toLocaleString()} points (seed T ${R.seedT}, radius ${R.r} cells)`;
 if(typeof dirty!=='undefined')dirty=true}
function init(){const A=[],Bq=[],Cs=[],Vv=[],Rr=[],SA=[];let si=0,pb=0;
 for(const L of S.lines){const r=((si++*0.6180339887)%1);for(let i=0;i+1<L.length;i++){const a=L[i],b=L[i+1];SA.push(pb+i,pb+i+1);
  for(const [e,sd] of [[0,-1],[0,1],[1,1],[0,-1],[1,1],[1,-1]]){A.push(a[0],a[1],a[2]);Bq.push(b[0],b[1],b[2]);Cs.push(e,sd);Vv.push(e?b[3]:a[3]);Rr.push(r)}}pb+=L.length}
 N=Vv.length;NPT=pb;SEG=Uint32Array.from(SA);SEGN=SA.length/2;HP=new Uint8Array(NPT);HDA=new Float32Array(N);
 const vs=`#version 300 es
in vec3 pa,pb;in vec2 es;in float v,rr,hd;uniform mat4 M;uniform vec3 E;uniform vec2 R;uniform float wpx;out float val,dist,rnd;flat out float hid;
void main(){vec4 ca=M*vec4(pa,1.),cb=M*vec4(pb,1.);vec4 c=es.x>.5?cb:ca;
 vec2 sa=ca.xy/max(ca.w,1e-3)*R,sb=cb.xy/max(cb.w,1e-3)*R,d=sb-sa;d=length(d)>1e-4?normalize(d):vec2(1.,0.);vec2 nrm=vec2(-d.y,d.x);
 c.xy+=nrm*es.y*wpx/R*c.w;gl_Position=c;val=v;rnd=rr;hid=hd;dist=length((es.x>.5?pb:pa)-E);}`;
 const fs=`#version 300 es
precision highp float;uniform highp sampler2D DPT,RZT;uniform vec2 RS;uniform float br,beh,lo,hi,gm,bv,mn,frac,OD,PO;uniform int NA,GL,SU;uniform vec3 CA[12];in float val,dist,rnd;flat in float hid;out vec4 o;
// transmittance 1 - A at depth z from the plume record (the viewer's RZ): piecewise linear through the recorded depths of
// A = .25, .5, .75, .99 (Tr .75, .5, .25, .01); a level never reached: flat at the last reached one
float tr(float z,vec4 R){if(R.x>1e29)return 1.;float zs[5]=float[5](0.,R.x,R.y,R.z,R.w),ts[5]=float[5](1.,.75,.5,.25,.01);
 for(int i=1;i<5;i++){if(zs[i]>1e29)return ts[i-1];if(z<zs[i])return mix(ts[i-1],ts[i],(z-zs[i-1])/max(zs[i]-zs[i-1],1e-6));}return ts[4];}
void main(){if(val<mn||rnd>frac)discard;if(hid>0.5&&SU==0)discard;float d=texture(DPT,gl_FragCoord.xy/RS).r;vec4 R=texture(RZT,gl_FragCoord.xy/RS);float k=(d>0.&&dist>d)?beh:1.;
 k*=mix(1.,tr(max(dist-OD,0.),R),PO);   // plumes further than OD km in front (beyond the own flame) block it by their opacity; PO 0 = off
 float t=clamp((val-lo)/max(hi-lo,1e-6),0.,1.),x=pow(t,gm)*float(NA-1);int i=min(int(x),NA-2);vec3 c=mix(CA[i],CA[i+1],x-float(i))/255.;
 float f=1.-bv+bv*t;float dm=1.;if(hid>0.5){c=vec3(.8,.25,.25);dm=.45;}
 if(GL==1)o=vec4(c*br*k*f*dm,1.);else o=vec4(c*min(br,1.)*f,min(br,1.)*k*dm);}`;
 const sh=(ty,s)=>{const x=gl.createShader(ty);gl.shaderSource(x,s);gl.compileShader(x);if(!gl.getShaderParameter(x,gl.COMPILE_STATUS))throw new Error('strand shader: '+gl.getShaderInfoLog(x));return x};
 PRG=gl.createProgram();gl.attachShader(PRG,sh(gl.VERTEX_SHADER,vs));gl.attachShader(PRG,sh(gl.FRAGMENT_SHADER,fs));gl.linkProgram(PRG);
 if(!gl.getProgramParameter(PRG,gl.LINK_STATUS))throw new Error('strand link: '+gl.getProgramInfoLog(PRG));
 VAO=gl.createVertexArray();gl.bindVertexArray(VAO);
 for(const [a,n,nm] of [[A,3,'pa'],[Bq,3,'pb'],[Cs,2,'es'],[Vv,1,'v'],[Rr,1,'rr']]){const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(a),gl.STATIC_DRAW);const l=gl.getAttribLocation(PRG,nm);gl.enableVertexAttribArray(l);gl.vertexAttribPointer(l,n,gl.FLOAT,false,0,0)}
 HDB=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,HDB);gl.bufferData(gl.ARRAY_BUFFER,HDA,gl.DYNAMIC_DRAW);{const l=gl.getAttribLocation(PRG,'hd');gl.enableVertexAttribArray(l);gl.vertexAttribPointer(l,1,gl.FLOAT,false,0,0)}
 gl.bindVertexArray(null);for(const n of ['M','E','R','wpx','DPT','RZT','RS','br','beh','lo','hi','gm','bv','mn','frac','OD','PO','NA','GL','SU','CA'])U[n]=gl.getUniformLocation(PRG,n)}
window.drawStrands=(W,H)=>{if(!WRAP&&typeof buildBars==='function'){const ob=buildBars;buildBars=function(){ob();vbar()};WRAP=1;BK='';buildBars()}
 bar();if(!LS.show)return;if(!MCS)decodeMC();if(!MCP)return;if(!PRG)init();
 const R=readRule();if(R.ok&&(!APPLIED||APPLIED.seedT!==R.seedT||APPLIED.r!==R.r))applyRule(R);
 const B=basis(),eye=[cam.tx,cam.ty,cam.tz].map((v,i)=>v-B.fw[i]*cam.d),an=anchors().slice(0,12);
 gl.useProgram(PRG);gl.bindVertexArray(VAO);gl.uniformMatrix4fv(U.M,false,mat(B,eye,W/H));gl.uniform3fv(U.E,eye);gl.uniform2f(U.R,W/2,H/2);gl.uniform1f(U.wpx,LS.width_px*(devicePixelRatio||1)/2);
 gl.uniform1i(U.DPT,21);gl.uniform1i(U.RZT,23);gl.uniform1f(U.OD,LS.own_depth);gl.uniform1f(U.PO,LS.plume_occlusion);gl.uniform2f(U.RS,W,H);gl.uniform1f(U.br,LS.brightness);gl.uniform1f(U.beh,LS.behind_shell);gl.uniform1f(U.lo,LS.c_lo);gl.uniform1f(U.hi,LS.c_hi);
 gl.uniform1f(U.gm,LS.gamma);gl.uniform1f(U.bv,LS.value_brightness);gl.uniform1f(U.mn,LS.min_lrat);gl.uniform1f(U.frac,LS.fraction);
 gl.uniform1i(U.NA,an.length);gl.uniform1i(U.GL,LS.glow?1:0);gl.uniform1i(U.SU,LS.show_suppressed?1:0);gl.uniform3fv(U.CA,new Float32Array(an.flat().concat(Array(36-3*an.length).fill(0))));
 gl.enable(gl.BLEND);if(LS.glow)gl.blendFunc(gl.ONE,gl.ONE);else gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
 gl.drawArrays(gl.TRIANGLES,0,N);gl.disable(gl.BLEND);gl.bindVertexArray(null)};})();</script></body>"""


def unz(s):
    return zlib.decompress(base64.b64decode(s))


def z64(a):
    b = np.ascontiguousarray(a, np.uint16).reshape(-1).view(np.uint8).reshape(-1, 2)
    return base64.b64encode(zlib.compress(np.concatenate([b[:, 0], b[:, 1]]).tobytes(), ZLEVEL)).decode()


# ---------------------------------------------------------------- the lrat rule (THE one place: every script calls these)
def reduced_hot(path, nb, T=None):
    """bool per cell (flat, nb * 4096) of a reduced temperature file (before the Gaussian): True where the value is >= T
    (default SEED_T); a cell without a value is False"""
    logT = np.log10(SEED_T if T is None else T)
    hot = np.zeros(nb * 4096, bool)
    with h5py.File(path, "r") as f:
        d = f["temp"]
        if d.shape[0] != nb:
            raise Fatal(f"{path} has {d.shape[0]} blocks, the density file {nb}: not the same file")
        a0, a1 = d.attrs["log10_min"], d.attrs["log10_max"]
        for c in range(0, nb, 512):
            q = d[c:c + 512].reshape(-1).astype(np.float64)
            hot[c * 4096:c * 4096 + q.size] = (q > 0) & (a0 + (q - 1) / 65534 * (a1 - a0) >= logT)
    return hot


def reduced_raw(path, nb, key="temp"):
    """the codes of a reduced file exactly as stored (flat, nb * 4096, 0 = no value) and their range (log10_min, log10_max):
    the seeds' temperatures are read this way (the rule's reduced_hot: the same values)"""
    with h5py.File(path, "r") as f:
        d = f[key]
        if d.shape[0] != nb:
            raise Fatal(f"{path} has {d.shape[0]} blocks, the density file {nb}: not the same file")
        q = np.asarray(d[:], np.uint16).reshape(-1)
        return q, float(d.attrs["log10_min"]), float(d.attrs["log10_max"])


def reduced_codes(path, nb):
    """the unsuppressed lrat codes of an original, from its reduced lrat file, encoded as make_html.py's t_enc does (the
    range of the values in use, 16 bit): (flat codes, lo, hi). The in-place update starts here: the page's stored lrat
    may be from an older run, and removing cells cannot be undone."""
    with h5py.File(path, "r") as f:
        d = f["lrat"]
        if d.shape[0] != nb:
            raise Fatal(f"{path} has {d.shape[0]} blocks, the density file {nb}: not the same file")
        a0, a1 = d.attrs["log10_min"], d.attrs["log10_max"]
        cmin, cmax = 65535, 0
        for c in range(0, nb, 512):
            q0 = d[c:c + 512]
            if (q0 > 0).any():
                cmin, cmax = min(cmin, int(q0[q0 > 0].min())), max(cmax, int(q0.max()))
        lo, hi = (a0 + (cmin - 1) / 65534 * (a1 - a0), a0 + (cmax - 1) / 65534 * (a1 - a0)) if cmax else (0.0, 1.0)
        q = np.zeros((nb, 16, 16, 16), np.uint16)
        for c in range(0, nb, 512):
            q0 = d[c:c + 512]
            la = a0 + (q0.astype(np.float64) - 1) / 65534 * (a1 - a0)
            q[c:c + len(q0)] = np.where(q0 > 0, 1 + np.round((la - lo) / (hi - lo) * 65534), 0)
    return q.reshape(-1), float(lo), float(hi)


def temp_hot(T, lo, hi):
    """bool per cell (flat codes T of a viewer's temperature over [lo, hi]): True where the value is >= SEED_T; code 0 False.
    The in-between's seeds: its own (final, smoothed) temperature, the only one it has"""
    T = np.asarray(T).reshape(-1)
    return (T > 0) & (lo + (T.astype(np.float64) - 1) / 65534 * (hi - lo) >= np.log10(SEED_T))


def cell_centres(blo, bdx, k):
    """centre (km, x y z) and size (km) of cells k (flat indices: block * 4096 + cell, [z, y, x] order of the codes)"""
    b, c = k // 4096, k % 4096
    loc = np.stack([c % 16, (c // 16) % 16, c // 256], 1) + 0.5
    return blo[b] + loc * bdx[b][:, None], bdx[b]


def suppress_lrat(lrat_ok, hot, blo, bdx, radius=None):
    """THE lrat rule. lrat_ok: bool per cell (flat, nb * 4096), the cell's lrat is above LRAT_MIN. hot: bool per cell, the
    cell's temperature is >= SEED_T (reduced_hot for an original, temp_hot for an in-between). Seed = a lrat cell that is not
    hot. Every lrat cell within radius cells (of the seed's own cell size, every direction) of a seed is set to no value,
    seeds included. blo (nb, 3) and bdx (nb,) in km. Returns bool per cell: True = set to no value (all False: no seed)."""
    radius = SEED_RADIUS_CELLS if radius is None else radius
    hide = np.zeros(lrat_ok.size, bool)
    idx = np.flatnonzero(lrat_ok)
    seeds = idx[~hot[idx]]
    if seeds.size == 0:
        return hide
    blo = np.asarray(blo, np.float32).astype(np.float64)        # (the stored precision, whoever calls)
    bdx = np.asarray(bdx, np.float32).astype(np.float64)
    p_l, _ = cell_centres(blo, bdx, idx)
    p_s, sz = cell_centres(blo, bdx, seeds)
    near = cKDTree(p_l).query_ball_point(p_s, r=radius * sz)
    hide[idx[np.concatenate([np.asarray(j, np.int64) for j in near])]] = True
    return hide


def lrat_with_rule(L, lo, hi, hot, blo, bdx):
    """the lrat codes L (over [lo, hi]) with the rule applied: a new flat array, and the number of cells set to no value"""
    L = np.asarray(L, np.uint16).reshape(-1)
    ok = (L > 0) & (lo + (L.astype(np.float64) - 1) / 65534 * (hi - lo) > np.log10(LRAT_MIN))
    hide = suppress_lrat(ok, hot, blo, bdx)
    out = L.copy()
    out[hide] = 0
    return out, int(hide.sum())


def pack_lrat(L):
    """codes as the HTML stores them (low bytes then high bytes, zlib 9, base64): the same text as make_html's t_pack
    and make_inbetween's b64z, so an updated page is byte for byte the one a fresh run makes"""
    v = np.ascontiguousarray(L, np.uint16).reshape(-1).view(np.uint8).reshape(-1, 2)
    return base64.b64encode(zlib.compress(np.concatenate([v[:, 0], v[:, 1]]).tobytes(), 9)).decode()


def rule_mark_in(hb):
    """the lrat rule's mark in a viewer's head (bytes or mapped), or b'': any parameters"""
    m = re.search(rb'<meta name="lrat_rule" content="[^"]*">', bytes(hb[:4000]))
    return m.group() if m else b""


def rule_done(path):
    """a final viewer whose strands carry the rule's minima (LRAT_STRANDS_MARK in its head)? (older: updated in place)"""
    with open(path, "rb") as fh:
        return LRAT_STRANDS_MARK.encode() in fh.read(4000)


# the settings.json keys the page reads and saves (everything else of a settings file is carried through, see "keep")
PAGE_TOP = {"file", "time_s", "viewer", "saved", "fields", "slider_ranges", "camera", "effects", "render_scale",
            "lrat_strands", "lrat_rule", "ray_step", "passes", "keep"}
PAGE_FIELD = {"name", "visible", "colormap", "layer_values", "band_width_dex", "band_falloff", "colorbar_min", "colorbar_max",
              "slider_ranges", "opacity", "gamma", "ambient", "specular", "edge_glow", "brightness", "contrast", "gamma_image",
              "fade", "fade_sharpness", "color", "custom_stops"}
LRAT_RULE = {"seed_T": 1e9, "radius_cells": 6}   # the lrat rule when a settings file has none (make_html.py --lrat-rule)


def make_def(st):
    """viewer settings of the final viewers (and of viewer_settings.js) from the SETTINGS file. The page saves every key
    of a settings file it has a control for; "keep" holds the rest (top level and per field), so a save returns them unchanged"""
    fields = []
    for fo in st["fields"]:
        d = dict(vis=fo["visible"] and fo["name"] != "lrat", cmap=fo["colormap"], vals=[float(np.log10(v)) for v in fo["layer_values"]],
                 th=fo.get("band_width_dex", 0.0), bp=fo.get("band_falloff", 0.0), op=fo["opacity"], ga=fo["gamma"], am=fo["ambient"],
                 sp=fo["specular"], eg=fo["edge_glow"], br=fo["brightness"], co=fo["contrast"], gm=fo["gamma_image"],
                 rng=fo["slider_ranges"], fade=fo.get("fade", "off"), fz=fo.get("fade_sharpness", 0))
        if fo["name"] == "lrat":
            d["color"] = fo["color"]
        if fo.get("custom_stops") and fo["name"] != "lrat":   # custom colormap: the page builds the map, layers and colorbar from it
            d["stops"] = fo["custom_stops"]
        fields.append(d)
    c = st["camera"]
    keep = {"top": {k: v for k, v in st.items() if k not in PAGE_TOP},
            "fields": {fo["name"]: {k: v for k, v in fo.items() if k not in PAGE_FIELD} for fo in st["fields"]}}
    return dict(fields=fields, slider_ranges=st["slider_ranges"],
                cbar=[[float(np.log10(fo["colorbar_min"])), float(np.log10(fo["colorbar_max"]))] for fo in st["fields"]],
                effects=st["effects"], render_scale=st.get("render_scale", 1),
                lrat_strands=st.get("lrat_strands", {}),   # (every key of the panel, min_lrat included: as saved)
                lrat_rule=st.get("lrat_rule", LRAT_RULE), ray_step=st.get("ray_step", 0.5), passes=st.get("passes", 16),
                keep=keep,
                camera=dict(az=c["azimuth_deg"], el=c["elevation_deg"], ro=c["roll_deg"], d=c["distance_km"], f=c["fov_deg"],
                            tx=c["look_at_km"][0], ty=c["look_at_km"][1], tz=c["look_at_km"][2]))


class Grid:
    """block lookup of one file and the cells around a block"""
    def __init__(self, D):
        self.nb = nb = D["nb"]
        self.blo = np.frombuffer(unz(D["blo"]), np.float32).reshape(nb, 3).astype(np.float64)
        self.bdx = np.frombuffer(unz(D["bdx"]), np.float32).astype(np.float64)
        self.rlo, self.s0 = float(D["rlo"]), float(self.bdx.min() * 16)
        self.ni = int(np.ceil(D["rspan"] / self.s0 - 1e-6))
        self.IX = np.zeros((self.ni,) * 3, np.int32)
        for b in range(nb):
            n, c = int(round(self.bdx[b] * 16 / self.s0)), np.round((self.blo[b] - self.rlo) / self.s0).astype(int)
            self.IX[c[2]:c[2] + n, c[1]:c[1] + n, c[0]:c[0] + n] = b + 1

    def cells(self, p):
        """raw cell index (block * 4096 + cell) holding each point (n, 3); -1 outside the data"""
        g = np.floor((p - self.rlo) / self.s0).astype(np.int64)
        ok = np.all((g >= 0) & (g < self.ni), 1)
        g[~ok] = 0
        o = self.IX[g[:, 2], g[:, 1], g[:, 0]].astype(np.int64) - 1
        ok &= o >= 0
        o[~ok] = 0
        c = np.clip(np.floor((p - self.blo[o]) / self.bdx[o][:, None]).astype(np.int64), 0, 15)
        return np.where(ok, o * 4096 + (c[:, 2] * 16 + c[:, 1]) * 16 + c[:, 0], -1)

    def around(self, Q, bs, P):
        """blocks bs with P cells on every side at their own cell size (n, z, y, x), float codes; outside the data: own edge"""
        k = np.arange(-P, 16 + P)
        Z, Y, X = np.meshgrid(k, k, k, indexing="ij")
        off = np.stack([X, Y, Z], -1).reshape(-1, 3) + 0.5
        own = ((np.clip(Z, 0, 15) * 16 + np.clip(Y, 0, 15)) * 16 + np.clip(X, 0, 15)).ravel()
        sh = ((X < 0) | (X > 15) | (Y < 0) | (Y > 15) | (Z < 0) | (Z > 15)).ravel()   # only these need a lookup
        own = np.asarray(bs)[:, None] * 4096 + own[None]
        c = self.cells((self.blo[bs][:, None, :] + off[sh][None] * self.bdx[bs][:, None, None]).reshape(-1, 3)).reshape(len(bs), -1)
        own[:, sh] = np.where(c >= 0, c, own[:, sh])
        return Q[own].astype(np.float64).reshape((len(bs),) + (16 + 2 * P,) * 3)


def gauss_temp(G, T):
    new = T.reshape(G.nb, 4096).copy()
    R = RADIUS
    for i in range(0, G.nb, BATCH):
        bs = np.arange(i, min(i + BATCH, G.nb))
        A = G.around(T, bs, R)
        keep = ~(A == 0).any((1, 2, 3))                    # a block next to empty space keeps its values
        if keep.any():
            F = gaussian_filter(A[keep], (0, SIGMA, SIGMA, SIGMA), mode="nearest", truncate=R / SIGMA)[:, R:-R, R:-R, R:-R]
            new[bs[keep]] = np.clip(np.floor(F.reshape(-1, 4096) + 0.5), 1, 65535)
    return new


def strand_dirs(G, L, ok):
    """the cells at or above TH (sorted raw indices) and the strand direction in each"""
    O2 = ok.reshape(G.nb, 4096)
    blocks, P, g, t = np.flatnonzero(O2.any(1)), 3, (0, GRAD_SIGMA, GRAD_SIGMA, GRAD_SIGMA), (0,) + (TENSOR_SIGMA,) * 3
    cells, dirs = [], []
    for i in range(0, len(blocks), BATCH):
        bs = blocks[i:i + BATCH]
        A = G.around(L, bs, P)
        A = np.where(A == 0, 1.0, A)
        gr = [gaussian_filter(A, g, order=o, mode="nearest") for o in ((0, 0, 0, 1), (0, 0, 1, 0), (0, 1, 0, 0))]
        J = np.stack([np.stack([gaussian_filter(gr[i] * gr[j], t, mode="nearest")[:, P:-P, P:-P, P:-P]
                                for j in range(3)], -1) for i in range(3)], -2).reshape(-1, 3, 3)
        m = O2[bs].ravel()
        cells.append((bs[:, None] * 4096 + np.arange(4096)[None]).ravel()[m])
        dirs.append(np.linalg.eigh(J[m])[1][:, :, 0])      # least change = along the structure
    if not cells:                                          # no lrat at the layer yet (early files)
        return np.zeros(0, np.int64), np.zeros((0, 3))
    return np.concatenate(cells), np.concatenate(dirs)


def trace(G, ok, C, DV, p0, sgn):
    """one direction for all seeds: points (steps, n, 4) and their count per seed"""
    n = len(p0)
    out, cnt = np.zeros((MAX_STEPS, n, 4)), np.zeros(n, int)
    p, d, act = p0.copy(), np.zeros((n, 3)), np.arange(n)
    for s in range(MAX_STEPS):
        c = G.cells(p[act])
        good = c >= 0
        good[good] = ok[c[good]]
        act, c = act[good], c[good]
        if not len(act):
            break
        t = DV[np.searchsorted(C, c)]
        if s == 0:
            t = t * sgn
        else:
            t = np.where(((t * d[act]).sum(1) < 0)[:, None], -t, t)
        out[s, act, :3], out[s, act, 3] = p[act], c
        cnt[act] += 1
        d[act] = t
        p[act] = p[act] + t * STEP * G.bdx[c // 4096][:, None]
    return out, cnt


RADIUS_MAX = 12                          # the live rule (viewer): whole radii 1..RADIUS_MAX cells (the strands' stored minima)
MC_NONE = 65535                          # a point with no seed code within RADIUS_MAX cells (or no seed at all)
PAIR_CHUNK = 4000                        # seeds per pair search (memory: their pairs at once)


def lrat_ok(L, lmin, lmax):
    """bool per cell (flat codes L over [lmin, lmax]): the cell's lrat is above LRAT_MIN. THE value test of the rule (also
    the strands' cells): every script uses this, so the live rule and suppress_lrat see the same cells"""
    return (L > 0) & (lmin + (L.astype(np.float64) - 1) / 65534 * (lmax - lmin) > np.log10(LRAT_MIN))


def seed_minima(G, okc, Tc, tlo, thi):
    """the rule's minima, per lrat cell of okc (sorted flat indices): uint16 (n, RADIUS_MAX); column k-1 = the lowest
    temperature code among the seeds within k cells (of the seed's own size) of the cell, MC_NONE where there is none.
    Every lrat cell is a candidate seed; Tc (flat codes over [tlo, thi], 0 = no value) gives each one's temperature.
    The live rule (viewer) hides a cell at radius k iff column k-1 < Q, Q = the first code whose value >= log10(seed T)
    (a seed is a cell whose value is below that), so the minima answer the rule for any seed T exactly."""
    out = np.full((len(okc), RADIUS_MAX), MC_NONE, np.uint16)
    if len(okc) == 0:
        return out
    pc, sz = cell_centres(G.blo, G.bdx, okc)
    tc = np.asarray(Tc, np.uint16).reshape(-1)[okc]
    tree = cKDTree(pc)
    for i in range(0, len(okc), PAIR_CHUNK):
        j = np.arange(i, min(i + PAIR_CHUNK, len(okc)))
        st = cKDTree(pc[j])
        pr = st.sparse_distance_matrix(tree, RADIUS_MAX * float(sz[j].max()), output_type="ndarray")
        src, tgt, d = j[pr["i"]], pr["j"].astype(np.int64), pr["v"]
        for k in range(1, RADIUS_MAX + 1):
            m = d <= k * sz[src]
            np.minimum.at(out[:, k - 1], tgt[m], tc[src[m]])
    return out


def strands(G, L, lmin, lmax, f, seeds, cells_out=None):
    """lrat strands of the UNSUPPRESSED codes L, written to f as JSON {lines: [[[x, y, z, log10 lrat], ...], ...], th, vmax,
    tr, mc}: the directions and the traces use every lrat cell (the live rule hides points, it does not re-trace).
    seeds = (Tc, tlo, thi): the seeds' temperature codes (flat, over [tlo, thi], 0 = no value). mc: base64 of zlib of the
    uint16 minima of every point (seed_minima, RADIUS_MAX per point, the points in the order of lines). cells_out (a list, tests):
    gets the traced cell of every point, in the order of lines. Returns the strands."""
    ok = lrat_ok(L, lmin, lmax)
    okc = np.flatnonzero(ok)
    dex = 65534 / (lmax - lmin)
    TH = np.floor(1 + (np.log10(LRAT_MIN) - lmin) * dex + 0.5) + 1
    MC = seed_minima(G, okc, seeds[0], seeds[1], seeds[2])
    C, DV = strand_dirs(G, L, ok)
    r = np.random.default_rng(1).random((len(C), 3))
    if MAX_STRANDS and len(C) > MAX_STRANDS:                               # a fixed random choice of the seeds (the directions use every cell)
        sel = np.sort(np.random.default_rng(2).choice(len(C), MAX_STRANDS, replace=False))
        Cs, r = C[sel], r[sel]
    else:
        Cs = C
    f.write(b'{"lines":[')
    n, mcs = 0, []
    for i in range(0, len(Cs), SEEDS):
        c = Cs[i:i + SEEDS]
        b, k = c // 4096, c % 4096
        p0 = G.blo[b] + (np.stack([k % 16, (k // 16) % 16, k // 256], 1) + r[i:i + SEEDS]) * G.bdx[b][:, None]
        F, nf = trace(G, ok, C, DV, p0, 1)
        B, nb = trace(G, ok, C, DV, p0, -1)
        cF, cB = F[..., 3].T.astype(np.int64), B[..., 3].T.astype(np.int64)     # the cells of the points (before the values)
        P, K = [], []
        for X, m in ((F, nf), (B, nb)):
            X[..., 3] = lmin + (L[X[..., 3].astype(np.int64)] - 1.0) / dex
            P.append(X.transpose(1, 0, 2))
            K.append(np.arange(MAX_STEPS)[None] < m[:, None])
        tot = nf + np.maximum(nb - 1, 0)
        two = tot >= 2                                      # a strand: the forward points reversed, then the backward ones
        M = np.concatenate([K[0][:, ::-1], K[1][:, 1:]], 1) & two[:, None]
        pts = np.concatenate([P[0][:, ::-1], P[1][:, 1:]], 1)[M].tolist()
        cc = np.concatenate([cF[:, ::-1], cB[:, 1:]], 1)[M]
        rows = ["[%.1f,%.1f,%.1f,%.3f]" % tuple(x) for x in pts]
        e = np.cumsum(tot[two]).tolist()
        txt = ",".join("[" + ",".join(rows[a:b]) + "]" for a, b in zip([0] + e[:-1], e))
        if txt:
            f.write((b"," if n else b"") + txt.encode())
            n += int(two.sum())
            mcs.append(MC[np.searchsorted(okc, cc)].astype("<u2").tobytes())
            if cells_out is not None:
                cells_out.append(cc)
    mc = base64.b64encode(zlib.compress(b"".join(mcs), ZLEVEL)).decode()
    f.write(('],"th":%s,"vmax":%s,"tr":[%s,%s],"mc":"%s"}' % (
        json.dumps(float(lmin + (TH - 1) / dex)), json.dumps(float(lmin + (max(int(L.max()), 1) - 1) / dex)),
        json.dumps(float(seeds[1])), json.dumps(float(seeds[2])), mc)).encode())
    return n


def page_template(template=TEMPLATE):
    t = open(template, encoding="utf-8").read()
    for a, b in [("if(f==2){bar.className=", "if(f==2){continue;bar.className="),
                 ("let cam={...DEF.camera},", "F[2].vis=false;   // lrat is drawn as strands only\nlet cam={...DEF.camera},"),
                 ("gl.uniform1i(gl.getUniformLocation(PB,'HDR'),EF.hdr?1:0);gl.drawArrays(gl.TRIANGLES,0,3);",
                  "gl.uniform1i(gl.getUniformLocation(PB,'HDR'),EF.hdr?1:0);gl.drawArrays(gl.TRIANGLES,0,3);if(window.drawStrands)drawStrands(W2,H2);"),
                 ("const D=__DATA__, DEF=__DEF__;", "const D=__DATA__, DEF=Object.assign(__DEF__,window.VIEWER_SETTINGS||{});   // "
                  "viewer_settings.js next to the file wins (make_final_html.py --settings: a settings change without rewriting files)")]:
        # (the comment's text above is part of every final viewer: kept as it was, so the files stay the same byte for byte)
        assert t.count(a) == 1, f"{template} does not have the expected code: {a[:50]}"
        t = t.replace(a, b)
    assert t.count("</body>") == 1 and t.count("</title>") == 1
    return t.replace("</title>", "</title>" + FINAL + '<script src="viewer_settings.js"></script>')




class Pages:
    """the final page parts from SETTINGS (a dict) and the template: one per process, made once"""
    def __init__(self, settings, template=TEMPLATE):
        set_lrat_rule(settings)
        self.DEF = make_def(settings)
        self.TPL = page_template(template)
        t = open(template, encoding="utf-8").read()
        self.CMN = re.findall(r"(\w+):\[\[", t[t.index("const CM={"):t.index("};", t.index("const CM={"))])   # the viewer's colormaps

    def emit(self, path, data, put_strands, name, tstr, nolrat=False, mark=""):
        """write the page straight to path.part, then replace path; data: pieces of the D text (bytes, or a function that
        writes its piece to the file); mark: more in the head (make_inbetween*.py: its method)"""
        tpl = self.TPL.replace("</title>", "</title>" + NOLRAT, 1) if nolrat else self.TPL
        if mark:
            tpl = tpl.replace("</title>", "</title>" + mark, 1)
        pre, post = tpl.replace("__DEF__", json.dumps(self.DEF)).replace("__NAME__", name).replace("__TIME__", tstr).split("__DATA__")
        pa, pb = post.split("</body>")
        ua, ub = UI.replace("__LS__", json.dumps(self.DEF["lrat_strands"])).replace("__CMN__", json.dumps(self.CMN)).split("__S__")
        try:
            with open(path + ".part", "wb") as f:
                f.write(pre.encode())
                for x in data:
                    x(f) if callable(x) else f.write(x)
                f.write((pa + ua).encode())
                n = put_strands(f)
                f.write((ub + pb).encode())
        except BaseException:
            if os.path.exists(path + ".part"):
                os.remove(path + ".part")              # nothing half-written left behind; an older file there is untouched
            raise
        os.replace(path + ".part", path)               # the old file is replaced only once the new one is complete
        return n

    def write(self, path, js, dens, lrat, D, T, L, late, name, tstr, seeds):
        """an original's final viewer from its codes: js = the D text cut where the three fields' code text goes (4 pieces;
        the temperature's goes between the first two: its Gaussian), dens / lrat their code text (bytes or a writer
        function), D the data (nb, blo, bdx, rlo, rspan, fields' lmin / lmax), T the temperature (before the Gaussian), L the
        UNSUPPRESSED lrat codes (nb * 4096), seeds = (Tc, tlo, thi) the seeds' temperature codes (final.reduced_codes of
        the reduced temperature file; the live rule reads them through the strands' minima); late (after LRAT_LAST_FILE):
        lrat removed (L, lrat not used). Returns the strands."""
        G = Grid(D)
        tz = z64(gauss_temp(G, T)).encode()
        f2 = D["fields"][2]
        if late:                                           # lrat removed: its codes all 0, no strands
            L = np.zeros(G.nb * 4096, np.uint16)
            lrat = z64(L).encode()
            seeds = (np.zeros(G.nb * 4096, np.uint16), 0.0, 1.0)
        enc = lambda x: x.encode() if isinstance(x, str) else x
        data = [enc(js[0]), tz, enc(js[1]), dens, enc(js[2]), lrat, enc(js[3])]
        return self.emit(path, data, lambda f: strands(G, L, f2["lmin"], f2["lmax"], f, seeds),
                         name, tstr, nolrat=late, mark=rule_mark() + LRAT_STRANDS_MARK)

    def refresh(self, path):
        """a final viewer with the current template and settings, its data and strands as they are"""
        with open(path, "rb") as fh:
            hb = fh.read()
        h = memoryview(hb)
        i0 = hb.index(b"const D=") + 8
        i1 = hb.index(b", DEF=", i0)
        k = hb.index(b"const S=", i1) + 8
        e = min(x for x in (hb.find(b",CMN=", k), hb.find(b",$s=id=>", k)) if x >= 0)   # end of the strands
        name, tstr = page_name_time(hb)
        self.emit(path, [h[i0:i1]], lambda f: f.write(h[k:e]), name, tstr, nolrat=NOLRAT.encode() in hb[:4000],
                  mark=head_marks(hb))


def page_name_time(hb):
    """name and time text of a viewer page (bytes)"""
    return (hb[hb.index(b"<title>") + 7:hb.index(" – ".encode())].decode(),
            hb[hb.index(b"t = ") + 4:hb.index(" s ·".encode())].decode())


def number(path):
    """the original's number in a viewer's name (an in-between: its gap's first original)"""
    return int(re.search(r"_(\d{6})(_ib\d+of\d+)?_cellcenter", os.path.basename(path)).group(1))


def is_final(path):
    """a final viewer (MARK, any version, in its head)?"""
    if not os.path.exists(path):
        return False
    with open(path, "rb") as fh:
        return MARK.encode() in fh.read(4000)


def _ix(hb, sub, a=0):
    k = hb.find(sub, a)                                    # (find: also on a mapped file)
    if k < 0:
        raise ValueError(f"{sub!r} not found")
    return k


def page_fields(hb):
    """a viewer page (bytes or mapped): [i0, i1) of its D text, the three fields' code text spans, D without the code text"""
    i0 = _ix(hb, b"const D=") + 8
    i1 = _ix(hb, b", DEF=", i0)
    q = []
    for m in re.compile(rb'"q":\s*"').finditer(hb, i0, i1):
        if q and m.start() < q[-1][1]:
            continue
        q.append((m.end(), _ix(hb, b'"', m.end())))
    assert len(q) == 3, f"{len(q)} fields"
    D = json.loads(b"".join([hb[i0:q[0][0]], hb[q[0][1]:q[1][0]], hb[q[1][1]:q[2][0]], hb[q[2][1]:i1]]))
    return i0, i1, q, D


def page_codes(hb, q, nb, k):
    """16-bit codes (nb * 4096) of field k of a viewer page"""
    r, n = zlib.decompress(base64.b64decode(hb[q[k][0]:q[k][1]])), nb * 4096
    out = np.empty(n, "<u2")
    v = out.view(np.uint8).reshape(n, 2)
    v[:, 0], v[:, 1] = np.frombuffer(r, np.uint8, n), np.frombuffer(r, np.uint8, n, n)
    return out


def head_marks(hb, which=("inbetween", "lrat_rule", "lrat_strands")):
    """the head metas of a viewer page that a rewrite keeps (the in-between's method, the lrat rule's mark)"""
    names = "|".join(which)
    return "".join(m.group().decode() for m in re.finditer(rb'<meta name="(?:' + names.encode() + rb')" content="[^"]*">', bytes(hb[:4000])))


def finalize_page(pages, path, reduced):
    """an original viewer of the earlier make_html.py (not final) made final in place, from its own data (what
    make_final_html.py did), with the live lrat rule (reduced: the original's reduced temperature file, whose seeds' codes
    the strands' minima need). The page's lrat is taken as it is (the earlier make_html.py did not apply the rule to it).
    Returns the number of strands."""
    with open(path, "rb") as fh:
        hb = fh.read() if os.fstat(fh.fileno()).st_size < 1.5e9 else mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    h = memoryview(hb)
    i0, i1, q, D = page_fields(hb)
    name, tstr = page_name_time(hb[:20000])
    T = page_codes(hb, q, D["nb"], 0)
    late = number(path) > LRAT_LAST_FILE
    L = np.zeros(D["nb"] * 4096, np.uint16) if late else page_codes(hb, q, D["nb"], 2)
    js = [h[i0:q[0][0]], h[q[0][1]:q[1][0]], h[q[1][1]:q[2][0]], h[q[2][1]:i1]]
    seeds = reduced_raw(reduced, D["nb"], "temp")
    return pages.write(path, js, h[q[1][0]:q[1][1]], None if late else pack_lrat(L).encode(), D, T, L, late, name, tstr, seeds)


def lrat_rule_page(pages, path, reduced=None, reduced_lrat=None):
    """a FINAL viewer (any version) updated in place to the live lrat rule: its lrat codes the unsuppressed ones (the reduced
    lrat file), its strands drawn again from them with the seeds' minima (the seeds' temperature from the reduced temperature
    file). Every other byte is kept: the temperature and density text, the data. reduced: the original's reduced temperature
    file, reduced_lrat its reduced lrat file. None for both: an in-between with lrat, which cannot be updated in place (its
    lrat was interpolated from the originals: delete it and rerun make_inbetween.py). A late viewer (after LRAT_LAST_FILE: no
    lrat at all) only gets the marks. The page is replaced atomically. Returns the number of strands."""
    with open(path, "rb") as fh:
        hb = fh.read() if os.fstat(fh.fileno()).st_size < 1.5e9 else mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    h = memoryview(hb)
    i0, i1, q, D = page_fields(hb)
    name, tstr = page_name_time(hb[:20000])
    nb, f2 = D["nb"], D["fields"][2]
    late = number(path) > LRAT_LAST_FILE
    mark = head_marks(hb, ("inbetween",)) + rule_mark() + LRAT_STRANDS_MARK
    if late:
        def empty(fh):                                      # no lrat, no strands
            fh.write(b'{"lines":[],"th":0,"vmax":0,"tr":[0,1],"mc":""}')
            return 0
        return pages.emit(path, [h[i0:q[0][0]], h[q[0][0]:q[0][1]], h[q[0][1]:q[1][0]], h[q[1][0]:q[1][1]], h[q[1][1]:q[2][0]],
                                  h[q[2][0]:q[2][1]], h[q[2][1]:i1]], empty, name, tstr, nolrat=True, mark=mark)
    if not reduced or not reduced_lrat:
        raise Fatal(f"{path}: an in-between with lrat cannot be updated in place (its lrat was interpolated from the originals; "
                    "the fresh one differs): delete it and rerun make_inbetween.py")
    blo = np.frombuffer(unz(D["blo"]), np.float32).reshape(nb, 3)
    bdx = np.frombuffer(unz(D["bdx"]), np.float32)
    Lf, lo, hi = reduced_codes(reduced_lrat, nb)           # the original's unsuppressed lrat (its own range, 16 bit)
    if abs(lo - f2["lmin"]) > 1e-4 or abs(hi - f2["lmax"]) > 1e-4:   # (float32 rounding of the range differs by an ulp: same data)
        raise Fatal(f"{path}: lrat range {f2['lmin']}..{f2['lmax']} is not the reduced file's {lo}..{hi}: not its data")
    Tc, tlo, thi = reduced_raw(reduced, nb, "temp")          # the seeds' temperature, as the reduced file stores it
    G = Grid(D)
    lrat_text = pack_lrat(Lf).encode()
    data = [h[i0:q[0][0]], h[q[0][0]:q[0][1]], h[q[0][1]:q[1][0]], h[q[1][0]:q[1][1]], h[q[1][1]:q[2][0]], lrat_text, h[q[2][1]:i1]]
    return pages.emit(path, data, lambda fh: strands(G, Lf, f2["lmin"], f2["lmax"], fh, (Tc, tlo, thi)),
                      name, tstr, nolrat=NOLRAT.encode() in bytes(hb[:4000]), mark=mark)


def copy_from(path):
    """a writer of a file's bytes (streamed)"""
    def w(f):
        with open(path, "rb") as g:
            while c := g.read(STREAM):
                f.write(c)
    return w


def write_settings(dirs, DEF):
    """viewer_settings.js in each folder of dirs that exists: every final viewer takes its settings from it"""
    for d in dirs:
        if os.path.isdir(d):
            with open(os.path.join(d, "viewer_settings.js.part"), "w") as f:
                f.write("window.VIEWER_SETTINGS=" + json.dumps(DEF) + ";\n")
            os.replace(os.path.join(d, "viewer_settings.js.part"), os.path.join(d, "viewer_settings.js"))
