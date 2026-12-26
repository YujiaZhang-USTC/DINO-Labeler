'use strict';
const $=id=>document.getElementById(id), all=s=>[...document.querySelectorAll(s)];
const icons={
 folder:'M2 6a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2ZM2 10h20',
 switch:'M3 6h6m4 0h8M3 17h11m4 0h3M9 4v4h4V4zm5 11v4h4v-4Z',export:'M4 14v6h16v-6M12 15V3m-5 5 5-5 5 5',
 import:'M4 15v5h16v-5M12 3v12m-5-5 5 5 5-5',play:'M6 4v16l14-8z',left:'m15 5-7 7 7 7',right:'m9 5 7 7-7 7',down:'m6 9 6 6 6-6',
 search:'M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0Zm-2 5 6 6',cursor:'M4 3l16 9-7 1 4 7-3 1-4-7-5 5Z',
 box:'M4 4h16v16H4zM2 7V2h5m10 20h5v-5',poly:'M5 4h4v4H5zM16 7h4v4h-4ZM9 17h4v4H9zM9 6l7 3m1 2-5 6m-2 0L6 8',
 sparkle:'m4 18 11-11 3 3L7 21zM14 3v3M3 7h5M5.5 4.5v5M19 15v6M16 18h6',undo:'M3 10h11a6 6 0 0 1 0 12M3 10l6-6m-6 6 6 6',
 redo:'M21 10H10a6 6 0 0 0 0 12m11-12-6-6m6 6-6 6',eye:'M2 12q10-16 20 0Q12 28 2 12ZM15 12a3 3 0 1 1-6 0 3 3 0 0 1 6 0Z',
 fit:'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',trash:'M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15m-9 5v6m4-6v6',
 star:'m12 2 3 7 7 .5-5.5 5L18 22l-6-4-6 4 1.5-7.5-5.5-5L9 9z',
 layers:'M2 8l10-5 10 5-10 5zM2 12l10 5 10-5M2 16l10 5 10-5',keyboard:'M2 5h20v14H2zM6 9h.5m3.5 0h.5m3.5 0h.5m3.5 0h.5M6 12h.5m3.5 0h.5m3.5 0h.5m3.5 0h.5M8 15h8'
};
for(const i of all('[data-ico]'))i.innerHTML='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><path d="'+icons[i.dataset.ico]+'"/></svg>';
const labels={new:'未标注',auto:'待复核',draft:'草稿',imported:'已导入',confirmed:'已确认',reference:'参考帧'};
const palette=['#31ce99','#00bbdc','#bd76fa','#f6ab22','#f77376','#548cfd','#e271af','#90bd20'];
const color=c=>palette[Math.max(0,P.categories.indexOf(c))%palette.length];
const clone=a=>JSON.parse(JSON.stringify(a));
const enc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const clamp=(a,min,max)=>Math.max(min,Math.min(max,a));
const cv=$('canvas'), ctx=cv.getContext('2d');
let info,P,F,img,items=[],sel=-1,cat='',tool='rect',draftPts=[],past=[],future=[],drag,space=false,hidden=false;
let ox=0,oy=0,scale=1,page=0,order=[],busy=false,dirty=false,autosave,noticeTimer,jobTimer;
const chunk=40;
function toast(msg,error=false){
 const dlg=document.querySelector('dialog[open]');
 if(error && dlg){let a=dlg.querySelector('.error');if(!a){a=document.createElement('div');a.className='error';dlg.append(a)}a.textContent=msg;return}
 const t=$('toast');t.className=error?'error':'';t.textContent=msg;t.hidden=false;clearTimeout(noticeTimer);
 noticeTimer=setTimeout(()=>t.hidden=true,error?7000:3000)
}
function status(msg,warn=false){$('status').textContent=msg;$('statusBar').classList.toggle('warn',warn)}
async function api(op,data={}){
 const res=await fetch('/api/'+op,{method:'POST',headers:{'content-type':'application/json','x-dino':'1'},body:JSON.stringify({key:P?.key,...data})});
 const val=await res.json();if(!res.ok)throw Error(val.error||val.detail||'操作失败，请重新打开项目。');return val
}
function modal(id){const d=$(id);d.querySelector('.error')?.remove();if(!d.open)d.showModal()}
function message(title,text){$('infoTitle').textContent=title;$('infoBody').textContent=text;modal('infoModal')}
function guard(fn){
 return async function(...args){
  args[0]?.preventDefault?.();if(busy)return;
  busy=true;document.body.classList.add('busy');
  try{await fn(...args)}catch(ex){toast(ex.message,true);status(dirty?'草稿尚未写入，请重试':'操作未完成',true);console.error(ex)}
  finally{busy=false;document.body.classList.remove('busy');if(dirty&&!autosave)schedule()}
 }
}
for(const b of all('[data-close]'))b.onclick=()=>b.closest('dialog').close();
function showProject(){
 $('src').value=P?.source||info?.source||'';$('out').value=P?.out||'';$('task').value=P?.settings.task||'segmentation';
 updateOutHint();modal('projectModal')
}
function updateOutHint(){$('outHint').textContent='工作目录　'+($('out').value.trim()||$('src').value.trim().replace(/[\\/]+$/,'')+'_autolabeled_v11')}
$('src').oninput=()=>{$('out').value='';updateOutHint()};$('out').oninput=updateOutHint;
$('openProject').onclick=guard(async()=>{await flush();showProject()});
$('projectForm').onsubmit=guard(async()=>{await openProject($('src').value,$('out').value,$('task').value);$('projectModal').close()});
async function openProject(source,out='',task='segmentation'){
 const result=await api('open',{source,out,task});
 P=result;F=null;img=null;items=[];sel=-1;dirty=false;cat=P.categories[0]||'';page=0;$('filter').value='all';$('sort').value='index';$('query').value='';
 try{localStorage.setItem('dino-v11',JSON.stringify({source:P.source,out:P.out,task:P.settings.task}))}catch{}
 $('folderName').textContent=P.source.split(/[\\/]/).pop()||P.source;$('folderName').title=P.source;
 setTool(P.images[P.cursor].state==='new'?'rect':'select');
 drawPanel();await go(P.cursor);
}
function calcOrder(){
 const f=$('filter').value,q=$('query').value.toLowerCase().trim();
 order=P.images.map((_,i)=>i).filter(i=>{
  const row=P.images[i];
  if(q&&!row.name.toLowerCase().includes(q)&&!String(i+1).includes(q))return false;
  if(f==='all')return true;
  if(f==='todo')return ['draft','auto','imported'].includes(row.state);
  if(f==='empty')return row.count===0&&row.state!=='new';
  return row.state===f;
 });
 if($('sort').value==='low'){
  const rank=i=>{const r=P.images[i];return ({draft:-2,auto:0,imported:0,new:4,confirmed:6,reference:7})[r.state]+(!r.count?0:1+(r.score??0))};
  order.sort((a,b)=>rank(a)-rank(b)||a-b)
 }
}
function drawQueue(follow=false){
 if(!P)return;
 calcOrder();
 const pos=order.indexOf(F?.index);
 if(follow&&pos>=0)page=Math.floor(pos/chunk);
 const pages=Math.max(1,Math.ceil(order.length/chunk));page=clamp(page,0,pages-1);
 const n=P.images.length,verified=P.images.filter(r=>r.state==='confirmed').length,refs=P.images.filter(r=>r.state==='reference').length;
 $('total').textContent=n;$('verified').textContent='已确认 '+verified+' / '+n;$('refs').textContent='参考 '+refs;
 $('meter').style.width=(verified+refs)*100/n+'%';
 $('page').textContent=(page+1)+' / '+pages+' 页 · '+order.length+' 张';$('backPage').disabled=!page;$('nextPage').disabled=page===pages-1;
 const box=$('queue'),scroll=box.scrollTop;
 box.innerHTML=order.slice(page*chunk,(page+1)*chunk).map(i=>{
  const r=P.images[i],flag=r.score!=null&&r.state==='auto'?r.score.toFixed(2):r.count+' 个';
  return '<button class="queue-row '+(i===F?.index?'active':'')+'" data-i="'+i+'" title="'+enc(r.name)+'"><img loading="lazy" src="/image/'+P.key+'/'+i+'?small=true" alt=""><span class="qtext"><span class="qname">#'+String(i+1).padStart(3,'0')+'　'+enc(r.name.slice(-12))+'</span><span class="row"><span class="'+r.state+'">'+labels[r.state]+'</span><span class="dim">'+flag+'</span></span></span></button>'
 }).join('')||'<div class="blank">没有匹配图片</div>';
 box.scrollTop=scroll;
 if(follow){const b=box.querySelector('.active');if(b){const r=b.getBoundingClientRect(),q=box.getBoundingClientRect();if(r.bottom>q.bottom||r.top<q.top)box.scrollTop+=r.top-q.top-8}}
}
$('queue').onclick=guard(async e=>{const b=e.target.closest('[data-i]');if(b)await go(+b.dataset.i)});
for(const n of ['filter','sort','query'])$(n).oninput=()=>{page=0;drawQueue();$('queue').scrollTop=0};
$('backPage').onclick=()=>{page--;drawQueue();$('queue').scrollTop=0};$('nextPage').onclick=()=>{page++;drawQueue();$('queue').scrollTop=0};
function drawPanel(){
 if(!P)return;
 const s=P.settings;
 $('modelInfo').textContent=(s.model||info.model)+' · '+(s.device||'auto').toUpperCase();
 $('taskInfo').textContent=(s.task==='detection'?'目标检测':'实例分割')+' · '+({grabcut:'GrabCut',guided:'Guided',raw:'DINO'})[s.refinement];
 $('classes').innerHTML=P.categories.map((c,i)=>'<button class="label '+(cat===c?'active':'')+'" data-c="'+i+'" title="'+enc(c)+'"><i class="swatch" style="--swatch:'+color(c)+'"></i><span class="trunc">'+enc(c)+'</span>'+(i<9?'<small>'+(i+1)+'</small>':'')+'</button>').join('')||'<div class="blank">点击“新增”创建首个类别。</div>';
 $('objects').innerHTML=items.map((o,i)=>'<button data-o="'+i+'" class="obj '+(i===sel?'active':'')+'"><span class="dim">'+(i+1)+'</span><i class="swatch" style="--swatch:'+color(o.category)+'"></i><span class="trunc">'+enc(o.category)+'</span><span class="flex"></span><span class="dim">'+(o.confidence==null?'—':o.confidence.toFixed(3))+'</span></button>').join('')||'<div class="blank">选择类别后，在图上拖动框选目标。也可导入当前图的已有选框。</div>';
 $('num').textContent=items.length;
 const o=items[sel];$('objMeta').textContent=o?(o.shape_type==='rectangle'?'矩形':o.segmentation.length+' 个顶点')+' · '+Math.round(o.bbox[2]-o.bbox[0])+' × '+Math.round(o.bbox[3]-o.bbox[1])+' px':'';
 $('del').disabled=!o;$('cut').disabled=!o||o.shape_type!=='rectangle';$('reclass').disabled=!o||!cat||o.category===cat;
 $('reference').disabled=!items.length;$('reference').lastElementChild.textContent=F?.state==='reference'&&!dirty&&F.draft===null?'移出参考并保留确认':'设为参考帧';
 $('clear').disabled=!items.length;$('discard').disabled=!dirty&&F?.draft==null;$('reset').disabled=!F?.initial;
 $('undo').disabled=!past.length&&!draftPts.length;$('redo').disabled=!future.length;
 $('finish').hidden=tool!=='poly'||draftPts.length===0;$('finish').disabled=draftPts.length<3;
 if(F){
  $('fileState').textContent=dirty?'未保存':labels[F.draft!=null?'draft':F.state];
  $('filename').textContent=F.name;$('filename').title=F.name;$('fileId').textContent='#'+(F.index+1);
  $('dims').textContent=F.width+' × '+F.height+' px';
 }
}
$('classes').onclick=e=>{const b=e.target.closest('[data-c]');if(b){cat=P.categories[+b.dataset.c];drawPanel();paint()}};
$('objects').onclick=e=>{const b=e.target.closest('[data-o]');if(b){sel=+b.dataset.o;cat=items[sel].category;setTool('select');drawPanel();paint()}};
$('addClass').onclick=()=>{$('category').value='';modal('classModal');$('category').focus()};
$('classForm').onsubmit=guard(async()=>{const name=$('category').value.trim();await flush();P.categories=(await api('add',{name})).categories;cat=name;$('classModal').close();drawPanel()});
function syncRow(){
 const row=P.images[F.index];
 Object.assign(row,{state:F.draft==null?F.state:'draft',ref:F.state==='reference',count:(F.draft??F.objects).length,score:F.score,version:F.version});
}
async function write(action){
 clearTimeout(autosave);autosave=null;
 if(!F)return;
 const r=await api('edit',{i:F.index,version:F.version,action,objects:items});
 F=r.frame;P.categories=r.categories;dirty=false;syncRow();
 if(action!=='draft'){items=clone(F.draft??F.objects);sel=items.length?Math.min(Math.max(0,sel),items.length-1):-1;past=[];future=[]}
 drawQueue(true);drawPanel();paint();
 if(F.export_error)throw Error(F.export_error);
 status(action==='draft'?(F.draft==null?'已恢复上次保存':'草稿已自动保存'):action==='discard'?'草稿已放弃':'已保存并同步导出')
}
function schedule(){
 clearTimeout(autosave);autosave=setTimeout(async()=>{
  autosave=null;if(!dirty)return;
  if(busy||drag){schedule();return}
  busy=true;document.body.classList.add('busy');try{await write('draft')}catch(e){status('草稿未保存',true);toast(e.message,true)}finally{busy=false;document.body.classList.remove('busy')}
 },450)
}
async function flush(){
 if(draftPts.length)throw Error('请按 Enter 闭合多边形，或按 Esc 取消。');
 if(dirty)await write('draft');
}
async function go(i){
 await flush();
 if(i==null||!P.images[i])return;
 const pic=new Image();
 pic.src='/image/'+P.key+'/'+i;
 const [f]=await Promise.all([api('frame',{i}),pic.decode()]);
 F=f;img=pic;items=clone(F.draft??F.objects);sel=items.length?0:-1;past=[];future=[];drag=null;hidden=false;draftPts=[];
 if(!P.categories.includes(cat))cat=P.categories[0]||'';
 if(sel>=0){cat=items[sel].category;setTool('select')}
 else if(tool==='select')setTool('rect');
 $('empty').hidden=true;$('hide').classList.remove('active');
 drawPanel();drawQueue(true);fit();status(F.draft!=null?'已恢复草稿 · 尚未确认':F.state==='reference'?'参考帧已保护':'项目已打开');
}
function step(delta){
 const idx=order.indexOf(F.index);
 if(idx<0)return go(order[0]);
 const target=order[idx+delta];
 if(target==null)return toast(delta===1?'已到队列末尾':'已到队列开头');
 return go(target)
}
$('prev').onclick=guard(()=>step(-1));$('next').onclick=guard(()=>step(1));
async function save(advance){
 if(draftPts.length){finishPoly();return}
 if(!items.length&&F.state==='new'&&!confirm('确认本图没有目标，并作为空标注保存？'))return;
 const isRef=F.state==='reference';
 const current=F.index,index=order.indexOf(current),pool=order.slice(index+1).concat(order.slice(0,Math.max(0,index)));
 if(isRef&&!items.length)throw Error('请先恢复参考目标，或放弃草稿再移出参考。');
 await write(isRef?'reference':'confirm');
 if(advance){
  const pending=pool.filter(i=>['draft','auto','imported'].includes(P.images[i].state));
  const n=pending[0]??pool.find(i=>P.images[i].state==='new');
  if(n!=null){await go(n);status('上一张已确认并导出')}else toast('当前队列已复核完毕')
 }
}
$('save').onclick=guard(()=>save(false));$('confirm').onclick=guard(()=>save(true));
$('reference').onclick=guard(async()=>{
 if(draftPts.length)throw Error('请先完成多边形。');
 const remove=F.state==='reference'&&F.draft==null&&!dirty;
 if(!remove&&!items.length)throw Error('参考帧需要至少一个有效目标。');
 if(!remove&&P.settings.task==='segmentation'&&items.some(o=>o.shape_type==='rectangle')){
   if(!confirm('分割模式将先把参考框转为精细轮廓，再作为参考帧。继续吗？'))return;
   await cutBoxes(true)
 }
 await write(remove?'unreference':'reference');
 toast(remove?'已移出参考，人工结果仍会保留。':'已设为参考帧，可开始自动标注。')
});
$('boxes').onclick=guard(async()=>{
 const r=await api('boxes',{i:F.index});
 if(items.length&&!confirm('用原始 ISAT 外接框替换当前画面标注？可撤销。'))return;
 replaceItems(r.objects);cat=items[0].category;setTool('select');await flush();drawPanel()
});
async function cutBoxes(every){
 status('DINO 正在提取轮廓…',true);
 const keep=items.filter((o,i)=>o.shape_type!=='rectangle'||(!every&&sel!==i));
 const boxes=items.filter((o,i)=>o.shape_type==='rectangle'&&(every||sel===i));
 const out=(await api('cut',{i:F.index,objects:boxes})).objects;
 if(boxes.some(b=>!out.some(o=>o.category===b.category)))throw Error('部分目标未能提取，请单独调整选框。');
 const results=keep.concat(out);
 replaceItems(results);setTool('select')
}
$('cut').onclick=guard(()=>cutBoxes(false));
$('reset').onclick=()=>{if(F.initial&&confirm('恢复模型的初始预测？确认保存前可撤销。'))replaceItems(clone(F.initial))};
$('discard').onclick=guard(async()=>{if(confirm('放弃本图草稿，回到上次提交的版本？')){draftPts=[];await write('discard')}});
window.addEventListener('beforeunload',e=>{if(dirty||draftPts.length){e.preventDefault();e.returnValue=''}});

// All edits use source-image coordinates. Zoom and pan only change the display transform.
function setTool(v){
 if(draftPts.length&&tool!==v){toast('按 Enter 闭合多边形，或按 Esc 取消。');return}
 tool=v;
 for(const b of all('[data-tool]'))b.classList.toggle('active',b.dataset.tool===v);
 cv.style.cursor=v==='select'?'default':'crosshair';
 $('helpText').textContent=v==='poly'?'单击添加顶点　Enter 闭合　Esc 取消':v==='smart'?'拖动框选后自动抠图　滚轮缩放':'滚轮缩放　空格拖动画布　A / D 切图';
 if(P)drawPanel();
 paint()
}
for(const b of all('[data-tool]'))b.onclick=()=>setTool(b.dataset.tool);
const snapshot=()=>({items:clone(items),sel});
function changed(before){
 if(before){past.push(before);if(past.length>60)past.shift();future=[]}
 dirty=true;hidden=false;$('hide').classList.remove('active');
 status('正在暂存草稿…',true);schedule();drawPanel();paint();
}
function replaceItems(next){
 const old=snapshot();items=next;sel=next.length?0:-1;draftPts=[];changed(old)
}
function undo(redo=false){
 if(draftPts.length){draftPts.pop();drawPanel();paint();return}
 const src=redo?future:past,dst=redo?past:future;if(!src.length)return;
 dst.push(snapshot());const old=src.pop();items=old.items;sel=old.sel;changed()
}
$('undo').onclick=()=>undo();$('redo').onclick=()=>undo(true);
$('clear').onclick=()=>{if(confirm('清空本图标注？可撤销，确认后才会导出。'))replaceItems([])};
$('del').onclick=()=>{if(sel<0)return;const prev=snapshot();items.splice(sel,1);sel=Math.min(sel,items.length-1);changed(prev)};
$('reclass').onclick=()=>{if(sel<0||!cat)return;const before=snapshot();items[sel].category=cat;items[sel].confidence=null;changed(before)};
$('hide').onclick=()=>{hidden=!hidden;$('hide').classList.toggle('active',hidden);paint()};
function fit(){
 if(!img||!F)return;
 const w=cv.clientWidth,h=cv.clientHeight;
 scale=Math.max(.01,Math.min((w-36)/F.width,(h-36)/F.height));ox=(w-scale*F.width)/2;oy=(h-scale*F.height)/2;paint()
}
function zoom(factor,x=cv.clientWidth/2,y=cv.clientHeight/2){
 if(!img)return;
 const base=Math.min(cv.clientWidth/F.width,cv.clientHeight/F.height);
 const target=clamp(scale*factor,base*.18,base*18);
 ox=x-(x-ox)*target/scale;oy=y-(y-oy)*target/scale;scale=target;paint()
}
$('fit').onclick=fit;$('zoomIn').onclick=()=>zoom(1.25);$('zoomOut').onclick=()=>zoom(.8);
cv.onwheel=e=>{e.preventDefault();if(!drag)zoom(e.deltaY<0?1.16:1/1.16,e.offsetX,e.offsetY)};
new ResizeObserver(()=>{
 const d=window.devicePixelRatio||1;
 cv.width=Math.round(cv.clientWidth*d);cv.height=Math.round(cv.clientHeight*d);ctx.setTransform(d,0,0,d,0,0);fit()
}).observe($('stage'));
function boxOf(pts){const xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]);return [Math.min(...xs),Math.min(...ys),Math.max(...xs),Math.max(...ys)]}
function handles(o){
 if(o.shape_type==='polygon')return o.segmentation;
 const [x,y,r,b]=o.bbox;
 return [[x,y],[(x+r)/2,y],[r,y],[r,(y+b)/2],[r,b],[(x+r)/2,b],[x,b],[x,(y+b)/2]]
}
const pathOf=(pts,close=true)=>{
 const p=new Path2D();
 pts.forEach(([x,y],i)=>i?p.lineTo(x*scale+ox,y*scale+oy):p.moveTo(x*scale+ox,y*scale+oy));
 if(close)p.closePath();return p
};
function objectPath(o){
 if(o.shape_type==='polygon')return pathOf(o.segmentation);
 const p=new Path2D(),[x,y,r,b]=o.bbox;
 p.rect(x*scale+ox,y*scale+oy,(r-x)*scale,(b-y)*scale);return p
}
function handlePoint(p,c){
 const x=p[0]*scale+ox,y=p[1]*scale+oy;
 ctx.fillStyle=c;ctx.strokeStyle='#132334';ctx.lineWidth=1.2;ctx.fillRect(x-3.5,y-3.5,7,7);ctx.strokeRect(x-3.5,y-3.5,7,7)
}
function paint(){
 ctx.clearRect(0,0,cv.clientWidth,cv.clientHeight);
 if(!img||!F)return;
 ctx.drawImage(img,ox,oy,F.width*scale,F.height*scale);
 $('zoom').textContent=Math.round(scale*100)+'%';
 if(hidden)return;
 items.forEach((o,i)=>{
  const c=color(o.category),p=objectPath(o);
  ctx.fillStyle=c+(o.shape_type==='polygon'?'35':i===sel?'17':'06');ctx.fill(p);
  ctx.lineWidth=3.2;ctx.strokeStyle='#15233290';ctx.stroke(p);
  ctx.lineWidth=i===sel?2:1.6;ctx.strokeStyle=c;ctx.stroke(p);
  if(i===sel&&tool==='select'){
    let last;
    for(const h of handles(o)){
      if(last&&o.shape_type==='polygon'&&nearby(last,h))continue;
      handlePoint(h,c);last=h;
    }
  }
 });
 if(draftPts.length){
  ctx.lineWidth=2;ctx.strokeStyle=color(cat);ctx.stroke(pathOf(draftPts,false));
  if(draftPts.length>2){ctx.setLineDash([4,4]);ctx.stroke(pathOf([draftPts.at(-1),draftPts[0]],false));ctx.setLineDash([])}
  for(const p of draftPts)handlePoint(p,color(cat))
 }
 if(drag?.kind==='box'){
  const [x,y,r,b]=boxOf([drag.a,drag.b]);
  ctx.strokeStyle=color(cat);ctx.lineWidth=2;ctx.setLineDash([5,3]);ctx.strokeRect(ox+x*scale,oy+y*scale,(r-x)*scale,(b-y)*scale);ctx.setLineDash([])
 }
}
function addNew(newItems){
 const old=snapshot();items.push(...newItems);sel=items.length-1;changed(old);setTool('select')
}
function finishPoly(){
 if(draftPts.length<3){toast('多边形需要至少三个顶点。');return}
 const pts=draftPts;let area=0;
 pts.forEach(([x,y],i)=>{const [a,b]=pts[(i+1)%pts.length];area+=x*b-y*a});
 if(Math.abs(area)<1){toast('轮廓面积过小，请调整顶点。');return}
 draftPts=[];addNew([{category:cat,bbox:boxOf(pts),shape_type:'polygon',segmentation:pts,confidence:null}])
}
$('finish').onclick=finishPoly;
const point=e=>[clamp((e.offsetX-ox)/scale,0,F.width-1),clamp((e.offsetY-oy)/scale,0,F.height-1)];
const nearby=(p,q)=>Math.hypot(p[0]-q[0],p[1]-q[1])*scale<=8;
cv.onpointerdown=e=>{
 if(!img||busy||drag||e.button===2)return;
 cv.setPointerCapture(e.pointerId);
 if(space||e.button===1){drag={kind:'pan',x:e.offsetX-ox,y:e.offsetY-oy};return}
 if(hidden){toast('按 H 恢复标注后再编辑。');return}
 const pt=point(e);
 if(tool==='select'){
  let h=-1,distance=8;
  if(sel>=0)handles(items[sel]).forEach(([x,y],i)=>{
    const d=Math.hypot(x-pt[0],y-pt[1])*scale;
    if(d<distance){distance=d;h=i}
  });
  if(h<0){
   const hits=items.map((o,i)=>({o,i,area:(o.bbox[2]-o.bbox[0])*(o.bbox[3]-o.bbox[1])})).filter(({o})=>{
    ctx.save();ctx.resetTransform();const hit=ctx.isPointInPath(objectPath(o),e.offsetX,e.offsetY);ctx.restore();return hit
   });
   sel=hits.sort((a,b)=>a.area-b.area)[0]?.i??-1
  }
  if(sel>=0){cat=items[sel].category;drag={kind:'edit',before:snapshot(),h,a:pt}}
  drawPanel();paint();return
 }
 if(e.offsetX<ox||e.offsetY<oy||e.offsetX>=ox+scale*F.width||e.offsetY>=oy+scale*F.height)return;
 if(!cat){$('addClass').click();return}
 if(tool==='poly'){
  if(draftPts.length>=3&&nearby(pt,draftPts[0])){finishPoly();return}
  draftPts.push(pt);drawPanel();paint();return
 }
 drag={kind:'box',a:pt,b:pt}
};
cv.onpointermove=e=>{
 if(!F)return;
 const pt=point(e);$('coords').textContent='X '+Math.round(pt[0])+'   Y '+Math.round(pt[1]);
 if(!drag)return;
 if(drag.kind==='pan'){ox=e.offsetX-drag.x;oy=e.offsetY-drag.y}
 if(drag.kind==='box')drag.b=pt;
 if(drag.kind==='edit'){
  const o=items[sel],prev=drag.before.items[sel],h=drag.h;
  let [x,y,r,b]=prev.bbox;
  if(h<0){
   const dx=clamp(pt[0]-drag.a[0],-x,F.width-r),dy=clamp(pt[1]-drag.a[1],-y,F.height-b);
   o.bbox=[x+dx,y+dy,r+dx,b+dy];o.segmentation=prev.segmentation.map(([a,c])=>[a+dx,c+dy])
  }else if(o.shape_type==='polygon'){
   o.segmentation[h]=pt;o.bbox=boxOf(o.segmentation)
  }else{
   if([0,6,7].includes(h))x=Math.min(pt[0],r-1);
   if([2,3,4].includes(h))r=Math.max(pt[0],x+1);
   if([0,1,2].includes(h))y=Math.min(pt[1],b-1);
   if([4,5,6].includes(h))b=Math.max(pt[1],y+1);
   o.bbox=[x,y,r,b]
  }
 }
 paint()
};
function abortDraw(){
 if(drag?.before)items=drag.before.items;
 drag=null;draftPts=[];paint();drawPanel()
}
cv.onpointercancel=abortDraw;
cv.onpointerup=e=>{
 if(!drag)return;
 const d=drag;drag=null;
 if(d.kind==='edit'&&JSON.stringify(items)!==JSON.stringify(d.before.items)){
  items[sel].confidence=null;changed(d.before)
 }else if(d.kind==='box'){
  const bbox=boxOf([d.a,point(e)]),[x,y,r,b]=bbox;
  if(r-x<3||b-y<3){paint();toast('请拖动画框，宽高至少为 3 像素。');return}
  const obj={category:cat,bbox,segmentation:[],shape_type:'rectangle',confidence:null};
  if(tool==='smart')guard(async()=>{status('正在抠图…',true);addNew((await api('cut',{i:F.index,objects:[obj]})).objects)})();
  else addNew([obj])
 }
 paint()
};
$('keys').onclick=()=>message('快捷键','V　选择、移动、拖动定位点\nW　矩形框　　 P　多边形　　 S　智能抠图\n1–9　切换类别　　 Delete　删除目标\nA / D　上一张 / 下一张\nEnter　闭合多边形或确认并切图\nCtrl + S　保存并确认本图\nCtrl + Z / Y　撤销 / 重做\nH　隐藏或显示标注　　 F　适应画布\n空格 + 拖动　平移　　 鼠标滚轮　缩放\nEsc　取消当前绘制');
document.addEventListener('keydown',e=>{
 if(busy||!F||document.querySelector('dialog[open]')||/INPUT|SELECT|TEXTAREA/.test(e.target.tagName))return;
 const k=e.key.toLowerCase();
 if(k==='escape'){abortDraw();return}
 if(drag)return;
 if(k===' '){e.preventDefault();space=true;cv.style.cursor='grab';return}
 if(e.repeat||e.altKey||e.metaKey)return;
 if(e.ctrlKey){
  if(!['z','s','y'].includes(k))return;
  e.preventDefault();$(({z:'undo',y:'redo',s:'save'})[k]).click();return
 }
 const id={a:'prev',d:'next',h:'hide',f:'fit',delete:'del',enter:'confirm'}[k];
 if(id){e.preventDefault();$(id).click();return}
 if('123456789'.includes(k)&&P.categories[+k-1]){cat=P.categories[+k-1];drawPanel();paint();return}
 const mode={v:'select',w:'rect',s:'smart',p:'poly'}[k];if(mode)setTool(mode)
});
function release(){space=false;cv.style.cursor=tool==='select'?'default':'crosshair'}
window.addEventListener('keyup',e=>{if(e.key===' ')release()});window.addEventListener('blur',release);

const names={isat:'ISAT',yolo_det:'YOLO 检测',yolo_seg:'YOLO 分割',voc:'VOC',labelme:'LabelMe',coco:'COCO',vis:'预览图'};
$('formats').innerHTML=Object.entries(names).map(([v,k])=>'<label><input type="checkbox" name="fmt" value="'+v+'">'+k+'</label>').join('');
const defaults={device:'auto',fp16:true,purify:true,memory:false,preserve_edges:true,input_size:672,threshold:.4,similarity:.42,mask_threshold:.4,min_area:36,max_instances:0,epsilon:1.2,merge_gap:0,prior:0};
const floats=[['threshold','置信度阈值',1],['similarity','最低前景相似度',1],['mask_threshold','掩码阈值',1],['min_area','最小面积 / px²',1000000],['max_instances','每类上限 · 0 不限',500],['epsilon','多边形简化 / px',20],['merge_gap','同类框合并距离 / px',100],['prior','固定机位先验',.85]];
$('tune').innerHTML=floats.map(([k,name,max])=>'<label>'+name+'<input type="number" required min="0" step="'+(max<=1||k==='epsilon'?'.01':'1')+'" name="'+k+'" max="'+max+'"></label>').join('');
const options=$('settingsForm').elements;
function setFormats(f){for(const b of all('#formats input'))b.checked=f.includes(b.value)}
options.task.onchange=()=>{
 const det=options.task.value==='detection';options.refinement.value=det?'guided':'grabcut';
 setFormats(det?['yolo_det','voc','vis']:['isat','vis'])
};
$('openOptions').onclick=guard(async()=>{
 if(!P){showProject();return}
 await flush();
 const s={...defaults,model:info.model,...P.settings};
 for(const k of [...Object.keys(defaults),'task','model','refinement']){
  const el=options[k];if(el.type==='checkbox')el.checked=s[k];else el.value=s[k]
 }
 setFormats(s.formats);modal('settingsModal')
});
$('settingsForm').onsubmit=guard(async()=>{
 const s={};
 for(const k of [...Object.keys(defaults),'task','model','refinement']){
  const el=options[k];s[k]=el.type==='checkbox'?el.checked:el.type==='number'?+el.value:el.value.trim()
 }
 s.formats=all('#formats input:checked').map(el=>el.value);
 Object.assign(P,await api('settings',{settings:s}));$('settingsModal').close();drawPanel();toast('已保存，点“导出”可同步已有结果。')
});
$('import').onclick=guard(async()=>{
 if(!P){showProject();return}
 await flush();
 if(P.images.some(r=>r.version>0))throw Error('为保护当前工作，请选择新工作目录后导入。');
 $('labels').value='';$('fmt').value=P.settings.task==='detection'?'yolo_det':'isat';modal('importModal')
});
$('importForm').onsubmit=guard(async()=>{
 const r=await api('import',{folder:$('labels').value,format:$('fmt').value});
 Object.assign(P,r);cat=P.categories[0]||'';$('importModal').close();
 await go(Math.max(0,P.images.findIndex(row=>row.version>0)));toast('已导入 '+r.n+' 张，原始文件保持不变。')
});
$('export').onclick=guard(async()=>{
 await flush();status('同步导出中…',true);
 const {n}=await api('export');
 status('导出完成');message('已导出 '+n+' 张',P.settings.formats.map(f=>names[f]).join(' / ')+'\n\n输出目录\n'+P.out+'\n\n草稿只保存在项目中，导出使用最近一次提交的版本。')
});
$('eval').onclick=guard(async()=>{
 await flush();status('正在计算评测指标…',true);const r=await api('gt');
 const p=x=>(x*100).toFixed(2)+'%';
 const metric=r.task==='detection'?'bbox_miou':'mask_miou',desc=metric==='bbox_miou'?'框 IoU':'Mask IoU';
 message('模型评测 · '+r.evaluated_images+' 张','原始自动预测与同名 ISAT 真值对比，排除当前参考帧。\n\n类别平均 '+desc+'　'+p(r['overall_'+metric])+'\n平均 F1@0.5　'+p(r.overall_f1_50)+'\n\n'+Object.entries(r.per_category).map(([k,v])=>k+'　'+desc+' '+p(v[metric])+'　F1 '+p(v.f1_50)+'\nTP '+v.tp+'　FP '+v.fp+'　FN '+v.fn).join('\n\n'));status('评测完成')
});
$('run').onclick=guard(async()=>{
 if(!P){showProject();return}
 await flush();
 const n=k=>P.images.filter(r=>r.state===k).length;
 $('summary').textContent='参考 '+n('reference')+' 张　未处理 '+n('new')+' 张　自动结果 '+n('auto')+' 张';
 $('runTip').textContent=n('reference')?P.out:'请先绘制目标或导入 ISAT 框，再点击“设为参考帧”。';
 $('start').disabled=!n('reference')||!(n('auto')+n('new'));
 $('runForm').elements.scope.value=n('auto')?(n('new')?'remaining':'rerun'):'trial';
 modal('runModal')
});
function updateProgress(j){
 $('jobTitle').textContent='自动标注　'+j.done+' / '+j.total;
 $('jobName').textContent=j.message+'　'+j.elapsed+' 秒';$('jobBar').style.width=100*j.done/Math.max(j.total,1)+'%';
}
async function poll(){
 try{
  const j=await api('status');updateProgress(j);
  if(j.running){jobTimer=setTimeout(poll,420);return}
  const previous=P.images;
  Object.assign(P,await api('list'));
  if(j.done){
    $('filter').value='todo';$('sort').value='low';$('query').value='';calcOrder();
    const firstNew=order.find(i=>P.images[i].state==='auto'&&P.images[i].version!==previous[i].version);
    await go(firstNew??j.first)
  }
  $('progressModal').close();
  drawQueue(true);
  const msg=(j.stopped?'已停止':'已完成')+' '+j.done+' 张 · '+j.elapsed+' 秒';
  if(j.error){message('任务提示',j.error);status('已有进度已保留',true)}else{status(msg);toast(msg)}
 }catch(ex){$('progressModal').close();message('未能读取进度',ex.message+'。请检查本地服务，然后重新打开项目。')}
}
$('runForm').onsubmit=guard(async()=>{
 const j=await api('start',{scope:$('runForm').elements.scope.value});
 $('runModal').close();$('stop').disabled=false;updateProgress(j);modal('progressModal');jobTimer=setTimeout(poll,300)
});
$('progressModal').oncancel=e=>e.preventDefault();
$('stop').onclick=guard(async()=>{await api('stop');$('stop').disabled=true;$('jobName').textContent='正在保留已完成进度…'});
async function init(){
 try{
  info=await (await fetch('/api/info')).json();
  $('models').innerHTML=info.models.map(m=>'<option value="'+enc(m)+'"></option>').join('');
  let last=null;
  try{last=JSON.parse(localStorage.getItem('dino-v11'))}catch{}
  if(last?.source)await openProject(last.source,last.out,last.task);
  else if(info.source)await openProject(info.source);
  else showProject()
 }catch(e){showProject();toast(e.message,true)}
}
init();
