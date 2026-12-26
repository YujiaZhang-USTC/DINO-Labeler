'use strict';
const $=id=>document.getElementById(id), all=s=>[...document.querySelectorAll(s)];
const icons={
 folder:'M2 6a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2ZM2 10h20',
 switch:'M3 6h6m4 0h8M3 17h11m4 0h3M9 4v4h4V4zm5 11v4h4v-4Z',export:'M4 14v6h16v-6M12 15V3m-5 5 5-5 5 5',
 import:'M4 15v5h16v-5M12 3v12m-5-5 5 5 5-5',play:'M6 4v16l14-8z',left:'m15 5-7 7 7 7',right:'m9 5 7 7-7 7',down:'m6 9 6 6 6-6',
 search:'M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0Zm-2 5 6 6',cursor:'M4 3l16 9-7 1 4 7-3 1-4-7-5 5Z',
 box:'M4 4h16v16H4zM2 7V2h5m10 20h5v-5',poly:'M5 4h4v4H5zM16 7h4v4h-4ZM9 17h4v4H9zM9 6l7 3m1 2-5 6m-2 0L6 8',
 point:'M9 12a3 3 0 1 0 6 0 3 3 0 1 0-6 0M12 2v4m0 12v4M2 12h4m12 0h4',
 sparkle:'m4 18 11-11 3 3L7 21zM14 3v3M3 7h5M5.5 4.5v5M19 15v6M16 18h6',undo:'M3 10h11a6 6 0 0 1 0 12M3 10l6-6m-6 6 6 6',
 redo:'M21 10H10a6 6 0 0 0 0 12m11-12-6-6m6 6-6 6',eye:'M2 12q10-16 20 0Q12 28 2 12ZM15 12a3 3 0 1 1-6 0 3 3 0 0 1 6 0Z',
 fit:'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',trash:'M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15m-9 5v6m4-6v6',
 star:'m12 2 3 7 7 .5-5.5 5L18 22l-6-4-6 4 1.5-7.5-5.5-5L9 9z',
 layers:'M2 8l10-5 10 5-10 5zM2 12l10 5 10-5M2 16l10 5 10-5',keyboard:'M2 5h20v14H2zM6 9h.5m3.5 0h.5m3.5 0h.5m3.5 0h.5M6 12h.5m3.5 0h.5m3.5 0h.5m3.5 0h.5M8 15h8',
 copy:'M9 9h11v11H9zM5 15H4V4h11v1',history:'M3 12a9 9 0 1 0 3-6.7M3 4v5h5M12 7v5l3 2',
 report:'M8 4H6v16h12V4h-2M9 4h6v3H9zM8 10h8M8 14h5'
};
const icon=n=>'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><path d="'+icons[n]+'"/></svg>';
for(const i of all('[data-ico]'))i.innerHTML=icon(i.dataset.ico);
const labels={new:'未标注',auto:'待复核',draft:'草稿',imported:'已导入',confirmed:'已确认',reference:'参考帧',stale:'文件已变动'};
const palette=['#31ce99','#00bbdc','#bd76fa','#f6ab22','#f77376','#548cfd','#e271af','#90bd20'];
const color=c=>palette[Math.max(0,P.categories.indexOf(c))%palette.length];
const clone=a=>JSON.parse(JSON.stringify(a));
const enc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const clamp=(a,min,max)=>Math.max(min,Math.min(max,a));
const cv=$('canvas'), ctx=cv.getContext('2d'), menuEl=$('ctx');
let info,P,F,img,items=[],sel=-1,cat='',tool='rect',draftPts=[],past=[],future=[],drag,space=false,hidden=false;
let picked=new Set(),hover=-1,pixel=false,autoFit=true,preload=null,preloadTimer=null,evalBusy=false;
let modelState=null,modelPollTimer=null;
let ox=0,oy=0,scale=1,page=0,order=[],busy=false,dirty=false,autosave,noticeTimer,jobTimer;
let pointSeq=0,pointEpoch=0,pointPending=0,pointSlots=new Map(),pointMarkers=[],pointPromises=new Set();
const chunk=40;
function toast(msg,error=false){
 const dlg=error?document.querySelector('dialog[open]'):null;
 if(dlg){let a=dlg.querySelector('.error');if(!a){a=document.createElement('div');a.className='error';dlg.append(a)}a.textContent=msg;return}
 const t=$('toast');t.className='';t.textContent=msg;t.hidden=false;clearTimeout(noticeTimer);
 noticeTimer=setTimeout(()=>t.hidden=true,3000)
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

// Context menu for canvas operations.
function hideMenu(){menuEl.hidden=true;menuEl.innerHTML=''}
function openMenu(x,y,entries){
 menuEl.innerHTML=entries.map((en,i)=>'<button type="button" data-m="'+i+'"'+(en.disabled?' disabled':'')+'>'+enc(en.label)+'</button>').join('');
 menuEl.hidden=false;
 menuEl.style.left=Math.max(4,Math.min(x,innerWidth-menuEl.offsetWidth-6))+'px';
 menuEl.style.top=Math.max(4,Math.min(y,innerHeight-menuEl.offsetHeight-6))+'px';
 menuEl.onclick=e=>{const b=e.target.closest('[data-m]');if(!b)return;const en=entries[+b.dataset.m];hideMenu();en.action()}
}
document.addEventListener('pointerdown',e=>{if(!menuEl.hidden&&!menuEl.contains(e.target))hideMenu()},true);
window.addEventListener('blur',()=>hideMenu());

// Recent projects.
function readRecent(){try{const raw=JSON.parse(localStorage.getItem('dino-v14-recent')||localStorage.getItem('dino-v13-recent'));return Array.isArray(raw)?raw:[]}catch{return []}}
function rememberProject(){
 const entry={source:P.source,out:P.out,task:P.settings.task};
 try{
  const list=[entry,...readRecent().filter(x=>!(x.source===entry.source&&x.out===entry.out))].slice(0,8);
  localStorage.setItem('dino-v14-recent',JSON.stringify(list));
  localStorage.setItem('dino-v14',JSON.stringify(entry));
 }catch{}
}
function renderRecent(){
 const list=readRecent();$('recentWrap').hidden=!list.length;
 $('recent').innerHTML=list.map((r,i)=>'<button type="button" class="recent" data-r="'+i+'" title="'+enc(r.source+' → '+r.out)+'">'+icon('folder')+'<span class="rname">'+enc(r.source.split(/[\\/]/).pop()||r.source)+'</span><span class="rpath">'+enc(r.out||'')+'</span></button>').join('');
}
$('recent').onclick=e=>{
 const b=e.target.closest('[data-r]');if(!b)return;
 const r=readRecent()[+b.dataset.r];if(!r)return;
 $('src').value=r.source;$('out').value=r.out||'';$('task').value=r.task||'segmentation';updateOutHint();
};
$('clearRecent').onclick=()=>{try{localStorage.removeItem('dino-v14-recent')}catch{}renderRecent()};

// Startup preload status for the model.
function preloadText(p){
 if(!p)return '';
 return ({loading:'模型预加载中…',ready:'模型已预热',skipped:'启动预加载已跳过',error:'预加载失败，首次推理时重试'})[p.status]||'';
}
function drawModelInfo(){
 if(!P)return;
 const s=P.settings,base=(s.model||info?.model||'')+' · '+(s.device||'auto').toUpperCase(),t=preloadText(preload);
 $('modelInfo').textContent=base+(t?' · '+t:'');$('modelInfo').title=(preload?.message?preload.message.replace(/`/g,'')+' · ':'')+'点击打开模型管理';
}
function applyPreload(p){
 if(!p)return;
 const p2={status:p.status||'idle',model:p.model||'',message:p.message||''};
 if(JSON.stringify(p2)===JSON.stringify(preload))return;
 preload=p2;drawModelInfo();
 clearTimeout(preloadTimer);preloadTimer=null;
 if(p2.status==='loading')preloadTimer=setTimeout(refreshPreload,1500);
}
async function refreshPreload(){
 preloadTimer=null;
 try{const r=await (await fetch('/api/info')).json();if(r.status)applyPreload(r.status)}catch{}
}

// Model manager: ModelScope-first downloads, local directory import, optional HF fallback token.
function modelBadge(m){
 if(m.cached)return '<span class="badge ok">已缓存 · '+enc(m.size)+' · '+enc(m.source_label||'本地')+'</span>';
 if(m.gated)return m.modelscope_available?'<span class="badge info">DINOv3 协议 · ModelScope 免 Token</span>':'<span class="badge warn">需安装 modelscope 或 HF Token</span>';
 return '<span class="badge info">免 Token · 可直接下载</span>';
}
function setModelMsg(text,kind){
 const el=$('modelMsg');el.hidden=!text;el.className=kind||'';el.textContent=text||''
}
function drawModels(){
 const r=modelState;if(!r)return;
 const p=r.preload||{},auth=r.auth||{},dl=r.download||{};
 const pst={ready:'已就绪',loading:'进行中',skipped:'已跳过',error:'失败'}[p.status]||'未开始';
 $('modelStatus').innerHTML='<div>默认模型 <b>'+enc(r.default_model||'')+'</b> · 启动预加载：'+pst+' · ModelScope SDK：'+(r.modelscope_available?'可用':'未安装')+'</div><div>HF Token：'+(auth.has_token?'已保存 '+enc(auth.masked_token||'')+'（可选回退）':'未保存（可选，DINOv3 通常不需要）')+'</div>'+(p.message?'<div>'+enc(String(p.message).replace(/`/g,''))+'</div>':'');
 $('modelSourceState').textContent=r.modelscope_available?'下载源：ModelScope 优先':'下载源：HF 优先';
 const cur=(options.model.value||'').trim();
 $('modelList').innerHTML=r.models.map(m=>{
  const busy=!!dl.running&&dl.model===m.alias;
  const cls='modelrow'+(cur===m.alias?' current':'')+(busy?' downloading':'');
  let act='';
  if(busy)act='<span class="dim">下载中…</span>';
  else if(m.cached){
   act='<button type="button" class="small accent" data-use="'+enc(m.alias)+'">选用</button>';
   if(m.source==='local')act+='<button type="button" class="small quiet" data-forget="'+enc(m.alias)+'">移除绑定</button>';
  }else act='<button type="button" class="small primary" data-dl="'+enc(m.alias)+'"'+(dl.running?' disabled':'')+'>一键下载</button>';
  return '<div class="'+cls+'"><div class="minfo"><div class="mname">'+enc(m.label)+'</div><div class="mid">'+enc(m.repo_id)+'</div><div class="mid">'+modelBadge(m)+(busy&&dl.message?' · '+enc(dl.message):'')+'</div></div><div class="mact">'+act+'</div></div>';
 }).join('');
 const prevTarget=$('modelLocalTarget').value;
 $('modelLocalTarget').innerHTML=r.models.map(m=>'<option value="'+enc(m.alias)+'">'+enc(m.label)+'</option>').join('');
 if(prevTarget&&r.models.some(m=>m.alias===prevTarget))$('modelLocalTarget').value=prevTarget;
 else if(cur&&r.models.some(m=>m.alias===cur))$('modelLocalTarget').value=cur;
 $('modelsDirHint').textContent='模型目录：'+(r.models_dir||'')+'　·　DINOv3 从此目录读取；DINOv2 优先读取 HF 缓存。';
 $('tokenState').textContent=auth.has_token?('当前已保存：'+(auth.masked_token||'')+'（来源：'+(auth.source||'')+'）'):'当前未保存 HF Token。仅当 ModelScope 下载不可用时，才需要填写后从 Hugging Face 回退。';
 $('tokenClear').disabled=!auth.has_token;
}
async function loadModels(){
 const r=await api('models');modelState=r;drawModels();
 clearTimeout(modelPollTimer);modelPollTimer=null;
 if(r.download?.running)modelPollTimer=setTimeout(pollModels,900);
 return r;
}
async function pollModels(){
 modelPollTimer=null;
 try{
  const wasRunning=!!modelState?.download?.running;
  const r=await loadModels();
  const dl=r.download||{};
  if(wasRunning&&!dl.running){
   if(dl.error)setModelMsg('下载失败：\n'+dl.error,'err');
   else{setModelMsg('下载完成：'+(dl.path||''),'ok');toast('模型已下载并就绪，可在列表中选用。')}
   refreshPreload();
  }
 }catch(ex){setModelMsg(ex.message,'err')}
}
function modelAction(fn){
 return guard(async e=>{
  try{await fn(e)}catch(ex){setModelMsg(ex.message,'err');status('模型操作未完成',true)}
 });
}
async function showModels(){
 setModelMsg('');modal('modelModal');
 try{
  const r=await loadModels(),dl=r.download||{};
  if(!dl.running&&dl.error)setModelMsg('上次下载失败：\n'+dl.error,'err');
 }catch(ex){setModelMsg(ex.message,'err')}
}
$('modelModal').addEventListener('close',()=>{clearTimeout(modelPollTimer);modelPollTimer=null});
$('modelRefresh').onclick=modelAction(async()=>{setModelMsg('');await loadModels()});
$('modelList').onclick=modelAction(async e=>{
 const use=e.target.closest('[data-use]'),dl=e.target.closest('[data-dl]'),fg=e.target.closest('[data-forget]');
 if(use){
  const alias=use.dataset.use;options.model.value=alias;options.model.dispatchEvent(new Event('input',{bubbles:true}));
  if(P){Object.assign(P,await api('settings',{settings:{...P.settings,model:alias}}));drawPanel()}
  $('modelModal').close();toast(P?('已将 '+alias+' 设为当前推理模型。'):('已选用 '+alias+'，请先打开项目。'));return
 }
 if(fg){
  const m=modelState?.models.find(x=>x.alias===fg.dataset.forget);if(!m)return;
  if(!confirm('移除本地目录绑定？\n'+m.path+'\n仅取消绑定，不会删除磁盘文件。'))return;
  setModelMsg('');const r=await api('models_forget',{model:m.repo_id});modelState=r;drawModels();toast(r.notice||'已移除绑定');return
 }
 if(dl){
  if(modelState?.download?.running)return;
  setModelMsg('');const r=await api('models_download',{model:dl.dataset.dl,source:'auto'});
  modelState.download=r;drawModels();clearTimeout(modelPollTimer);modelPollTimer=setTimeout(pollModels,500);
 }
});
$('modelLocalSave').onclick=modelAction(async()=>{
 const path=$('modelLocalPath').value.trim(),model=$('modelLocalTarget').value;
 if(!path)throw Error('请填写本地模型目录路径。');
 setModelMsg('');const r=await api('models_register',{model,path});modelState=r;drawModels();$('modelLocalPath').value='';
 setModelMsg(r.notice||'已绑定本地目录。','ok');toast(r.notice||'已绑定本地目录。');
});
$('tokenSave').onclick=modelAction(async()=>{
 const token=$('tokenInput').value.trim();if(!token)throw Error('请粘贴 Hugging Face Read Token。');
 setModelMsg('');status('正在验证并保存 Token…',true);
 const r=await api('models_token',{token});modelState=r;drawModels();$('tokenInput').value='';
 setModelMsg(r.notice||'Token 已保存。','ok');toast('HF Token 已保存（可选回退）');status('就绪');
});
$('tokenClear').onclick=modelAction(async()=>{
 setModelMsg('');const r=await api('models_token_clear',{});modelState=r;drawModels();setModelMsg(r.notice||'已清除 Token。','ok');toast('已清除 HF Token。');
});
$('manageModels').onclick=()=>showModels();
$('modelInfo').onclick=()=>{if(P)showModels()};

function showProject(){
 $('src').value=P?.source||info?.source||'';$('out').value=P?.out||'';$('task').value=P?.settings.task||'segmentation';
 renderRecent();updateOutHint();modal('projectModal')
}
function updateOutHint(){$('outHint').textContent='工作目录　'+($('out').value.trim()||$('src').value.trim().replace(/[\\/]+$/,'')+'_autolabeled_v14')}
$('src').oninput=()=>{$('out').value='';updateOutHint()};$('out').oninput=updateOutHint;
$('openProject').onclick=guard(async()=>{await flush();showProject()});
$('projectForm').onsubmit=guard(async()=>{await openProject($('src').value,$('out').value,$('task').value);$('projectModal').close()});
async function openProject(source,out='',task='segmentation'){
 const result=await api('open',{source,out,task});
 P=result;F=null;img=null;items=[];sel=-1;dirty=false;cat=P.categories[0]||'';page=0;picked.clear();hover=-1;autoFit=true;hideMenu();updateHover(-1);
 pointEpoch++;pointPending=0;pointSlots.clear();pointMarkers=[];restoreView();
 rememberProject();
 $('folderName').textContent=P.source.split(/[\\/]/).pop()||P.source;$('folderName').title=P.source;
 const start=P.images[P.cursor]?.state==='stale'?Math.max(0,P.images.findIndex(r=>r.state!=='stale')):P.cursor;
 setTool(P.images[start]?.state==='new'?'rect':'select');
 drawPanel();await go(start);refreshPreload();
 if(P.stale?.length)toast('检测到 '+P.stale.length+' 张图片与原记录不一致，已标记为“文件已变动”并在自动标注时跳过。',true);
}
function calcOrder(){
 const f=$('filter').value,q=$('query').value.toLowerCase().trim();
 order=P.images.map((_,i)=>i).filter(i=>{
  const row=P.images[i];
  if(q&&!row.name.toLowerCase().includes(q)&&!String(i+1).includes(q))return false;
  if(f==='all')return true;
  if(f==='todo')return ['draft','auto','imported'].includes(row.state);
  if(f==='suspect')return (row.suspect?.score||0)>0;
  if(f==='empty')return row.count===0&&!['new','stale'].includes(row.state);
  return row.state===f;
 });
 const sort=$('sort').value;
 if(sort==='suspect'){
  const rank=i=>{const r=P.images[i],s=r.suspect?.score||0;return -s*10+({draft:-2,auto:0,imported:0,new:4,confirmed:6,reference:7,stale:9})[r.state]*.01+(!r.count?0:1+(r.score??0))*.001};
  order.sort((a,b)=>rank(a)-rank(b)||a-b)
 }else if(sort==='low'){
  const rank=i=>{const r=P.images[i];return ({draft:-2,auto:0,imported:0,new:4,confirmed:6,reference:7,stale:9})[r.state]+(!r.count?0:1+(r.score??0))-0.25*(r.suspect?.score||0)};
  order.sort((a,b)=>rank(a)-rank(b)||a-b)
 }
}
function drawQueue(follow=false){
 if(!P)return;
 calcOrder();
 const pos=order.indexOf(F?.index);
 if(follow&&pos>=0)page=Math.floor(pos/chunk);
 const pages=Math.max(1,Math.ceil(order.length/chunk));page=clamp(page,0,pages-1);
 const n=P.images.length,verified=P.images.filter(r=>r.state==='confirmed').length,refs=P.images.filter(r=>r.state==='reference').length,suspects=P.images.filter(r=>(r.suspect?.score||0)>0).length,todoN=P.images.filter(r=>['draft','auto','imported'].includes(r.state)).length;
 $('total').textContent=n;$('chipAll').textContent='全部 '+n;$('chipTodo').textContent='待复核 '+todoN;
 $('verified').textContent='已确认 '+verified;$('verified').title='已确认 '+verified+' / '+n+' · 点击查看已确认图片';$('refs').textContent='参考 '+refs;
 $('susCount').textContent='疑点 '+suspects;$('susCount').classList.toggle('warn',suspects>0);
 for(const b of all('.qchip[data-qf]'))b.classList.toggle('active',$('filter').value===b.dataset.qf);
 $('meter').style.width=(verified+refs)*100/n+'%';
 $('page').textContent=(page+1)+' / '+pages+' 页 · '+order.length+' 张';$('backPage').disabled=!page;$('nextPage').disabled=page===pages-1;
 const box=$('queue'),scroll=box.scrollTop;
 box.innerHTML=order.slice(page*chunk,(page+1)*chunk).map(i=>{
  const r=P.images[i],flag=r.state==='stale'?'—':r.score!=null&&r.state==='auto'?r.score.toFixed(2):r.count+' 个',sus=r.suspect;
  const tip=r.name+(sus?' — 疑点：'+sus.details.join('；'):''),st=r.state==='confirmed'?'✓ '+labels[r.state]:labels[r.state];
  return '<button class="queue-row '+(i===F?.index?'active':'')+(r.state==='confirmed'?' is-confirmed':'')+'" data-i="'+i+'" title="'+enc(tip)+'"><img loading="lazy" src="/image/'+P.key+'/'+i+'?small=true" alt=""><span class="qtext"><span class="qname">#'+String(i+1).padStart(3,'0')+'　'+enc(r.name.slice(-12))+'</span><span class="row"><span class="'+r.state+'">'+st+'</span>'+(sus?'<span class="qbadge suspect">疑点 '+sus.score+'</span>':'')+'<span class="dim">'+flag+'</span></span></span></button>'
 }).join('')||'<div class="blank">没有匹配图片</div>';
 box.scrollTop=scroll;
 if(follow){const b=box.querySelector('.active');if(b){const r=b.getBoundingClientRect(),q=box.getBoundingClientRect();if(r.bottom>q.bottom||r.top<q.top)box.scrollTop+=r.top-q.top-8}}
}
function viewStore(){try{return JSON.parse(localStorage.getItem('dino-v14-views')||'{}')||{}}catch{return {}}}
function saveView(){
 if(!P)return;
 try{
  const all=viewStore(),k=P.source+'\n'+P.out;
  delete all[k];all[k]={filter:$('filter').value,sort:$('sort').value};
  const keys=Object.keys(all);while(keys.length>30){delete all[keys.shift()]}
  localStorage.setItem('dino-v14-views',JSON.stringify(all));
 }catch{}
}
function restoreView(){
 const v=viewStore()[P.source+'\n'+P.out]||{};
 const fOk=all('#filter option').some(o=>o.value===v.filter),sOk=all('#sort option').some(o=>o.value===v.sort);
 $('filter').value=fOk?v.filter:'all';$('sort').value=sOk?v.sort:'index';$('query').value='';
}
$('queue').onclick=guard(async e=>{const b=e.target.closest('[data-i]');if(b)await go(+b.dataset.i)});
for(const b of all('.qchip[data-qf]'))b.onclick=()=>{$('filter').value=b.dataset.qf;saveView();page=0;drawQueue(true);$('queue').scrollTop=0};
for(const n of ['filter','sort','query'])$(n).oninput=()=>{if(n!=='query')saveView();page=0;drawQueue();$('queue').scrollTop=0};
$('backPage').onclick=()=>{page--;drawQueue();$('queue').scrollTop=0};$('nextPage').onclick=()=>{page++;drawQueue();$('queue').scrollTop=0};
function drawPanel(){
 if(!P)return;
 const s=P.settings;
 drawModelInfo();
 $('taskInfo').textContent=(s.task==='detection'?'目标检测':'实例分割')+' · '+({grabcut:'GrabCut',guided:'Guided',raw:'DINO'})[s.refinement];
 $('classes').innerHTML=P.categories.map((c,i)=>'<button class="label '+(cat===c?'active':'')+'" data-c="'+i+'" title="'+enc(c)+'"><i class="swatch" style="--swatch:'+color(c)+'"></i><span class="trunc">'+enc(c)+'</span>'+(i<9?'<small>'+(i+1)+'</small>':'')+'</button>').join('')||'<div class="blank">点击“新增”创建首个类别。</div>';
 for(const i of [...picked])if(i>=items.length)picked.delete(i);
 $('objects').innerHTML=items.map((o,i)=>'<div class="objrow'+(picked.has(i)?' picked':'')+'"><input type="checkbox" data-p="'+i+'"'+(picked.has(i)?' checked':'')+' title="勾选后可批量改类别或删除" aria-label="勾选目标 '+(i+1)+'"><button data-o="'+i+'" class="obj '+(i===sel?'active':'')+'"><span class="dim">'+(i+1)+'</span><i class="swatch" style="--swatch:'+color(o.category)+'"></i><span class="trunc">'+enc(o.category)+'</span><span class="flex"></span><span class="dim">'+(o.confidence==null?'—':o.confidence.toFixed(3))+'</span></button></div>').join('')||'<div class="blank">选择类别后，在图上拖动框选目标。也可导入当前图的已有选框。</div>';
 $('num').textContent=items.length;
 const o=items[sel];$('objMeta').textContent=o?(o.shape_type==='rectangle'?'矩形':o.segmentation.length+' 个顶点')+' · '+Math.round(o.bbox[2]-o.bbox[0])+' × '+Math.round(o.bbox[3]-o.bbox[1])+' px':'';
 const meta=[];
 if(F){
  if(F.state==='reference')meta.push('参考帧已保护 · 不参与 GT 评测');
  if(F.score!=null)meta.push('预测置信度 '+F.score.toFixed(2));
  if(F.total_ms)meta.push('推理 '+Math.round(F.infer_ms||0)+' ms · 合计 '+Math.round(F.total_ms)+' ms');
  if(F.state==='auto'&&F.task&&F.task!==s.task)meta.push('预测任务：'+(F.task==='detection'?'检测':'分割'));
 }
 $('frameMeta').textContent=meta.join(' · ');
 const sb=$('suspectBox');
 if(F?.suspect?.details?.length){
  sb.hidden=false;sb.innerHTML='<b>自动疑点（建议优先复核）</b><ul>'+F.suspect.details.map(d=>'<li>'+enc(d)+'</li>').join('')+'</ul>'
 }else{sb.hidden=true;sb.innerHTML=''}
 $('del').disabled=!o;$('cut').disabled=!o||o.shape_type!=='rectangle';$('reclass').disabled=!o||!cat||o.category===cat;
 $('batchBar').hidden=!picked.size;$('pickedNum').textContent='已勾选 '+picked.size+' 项';
 $('batchReclass').disabled=!cat||![...picked].some(i=>items[i]&&items[i].category!==cat);
 $('batchDel').disabled=!picked.size;
 $('copyPrev').disabled=!F||F.index===0;$('history').disabled=!F;
 $('reference').disabled=!items.length;$('reference').lastElementChild.textContent=F?.state==='reference'&&!dirty&&F.draft===null?'移出参考并保留确认':'设为参考帧';
 $('clear').disabled=!items.length;$('discard').disabled=!dirty&&F?.draft==null;$('reset').disabled=!F?.initial;
 $('undo').disabled=!past.length&&!draftPts.length;$('redo').disabled=!future.length;
 $('finish').hidden=tool!=='poly'||draftPts.length===0;$('finish').disabled=draftPts.length<3;
 $('pixel').classList.toggle('active',pixel);
 if(F){
  $('fileState').textContent=dirty?'未保存':labels[F.draft!=null?'draft':F.state];
  $('filename').textContent=F.name;$('filename').title=F.name;$('fileId').textContent='#'+(F.index+1);
  $('dims').textContent=F.width+' × '+F.height+' px';
 }
}
$('classes').onclick=e=>{const b=e.target.closest('[data-c]');if(b){cat=P.categories[+b.dataset.c];drawPanel();paint()}};
$('objects').onclick=e=>{
 const p=e.target.closest('[data-p]');
 if(p){const i=+p.dataset.p;if(p.checked)picked.add(i);else picked.delete(i);drawPanel();return}
 const b=e.target.closest('[data-o]');if(b){sel=+b.dataset.o;cat=items[sel].category;setTool('select');drawPanel();paint()}
};
$('batchReclass').onclick=()=>{
 if(!picked.size||!cat)return;
 const before=snapshot();for(const i of picked)if(items[i]){items[i].category=cat;items[i].confidence=null}changed(before)
};
$('batchDel').onclick=()=>{
 if(!picked.size)return;
 const before=snapshot();items=items.filter((_,i)=>!picked.has(i));sel=items.length?Math.min(Math.max(sel,0),items.length-1):-1;picked.clear();changed(before)
};
$('batchClear').onclick=()=>{picked.clear();drawPanel()};
$('addClass').onclick=()=>{$('category').value='';modal('classModal');$('category').focus()};
$('classForm').onsubmit=guard(async()=>{const name=$('category').value.trim();await flush();P.categories=(await api('add',{name})).categories;cat=name;$('classModal').close();drawPanel()});
function syncRow(){
 const row=P.images[F.index];
 Object.assign(row,{state:F.draft==null?F.state:'draft',ref:F.state==='reference',count:(F.draft??F.objects).length,score:F.score,version:F.version,suspect:F.suspect??null});
}
function applySuspects(map){
 if(!P||!map)return;
 for(const row of P.images){
  const s=map[row.name];
  row.suspect=s||null
 }
}
function accept(r){
 F=r.frame;P.categories=r.categories;if(r.counts)P.counts=r.counts;if(r.suspects)applySuspects(r.suspects);
 dirty=false;picked.clear();syncRow();
 items=clone(F.draft??F.objects);sel=items.length?Math.min(Math.max(0,sel),items.length-1):-1;
 if(!P.categories.includes(cat))cat=P.categories[0]||'';
 drawQueue(true);drawPanel();paint();
}
async function write(action){
 clearTimeout(autosave);autosave=null;
 if(!F)return;
 const sentIdx=F.index,sentVer=F.version,sentPayload=JSON.stringify(items);
 const r=await api('edit',{i:sentIdx,version:sentVer,action,objects:clone(items)});
 if(!P||!F||F.index!==sentIdx)return r;
 const liveNow=JSON.stringify(items);
 accept(r);
 if(liveNow!==sentPayload){
  items=JSON.parse(liveNow);dirty=true;drawQueue(true);drawPanel();paint();schedule();
  status('已保留保存期间的新修改，草稿继续同步…',true);
  return r
 }
 if(F.export_error)throw Error(F.export_error);
 status(action==='draft'?(F.draft==null?'已恢复上次保存':'草稿已自动保存'):action==='discard'?'草稿已放弃':'已保存并同步导出');
 return r
}
function schedule(){
 clearTimeout(autosave);autosave=setTimeout(async()=>{
  autosave=null;if(!dirty)return;
  if(busy||drag||pointPending>0){schedule();return}
  busy=true;document.body.classList.add('busy');try{await write('draft')}catch(e){status('草稿未保存',true);toast(e.message,true)}finally{busy=false;document.body.classList.remove('busy')}
 },450)
}
async function flush(){
 if(draftPts.length)throw Error('请按 Enter 闭合多边形，或按 Esc 取消。');
 if(pointPromises.size)await waitPoints();
 if(dirty)await write('draft');
}
function loadImage(src){
 return new Promise((res,rej)=>{
  const im=new Image();
  im.onload=()=>res(im);im.onerror=()=>rej(Error('图片加载失败，请确认原图可读。'));
  im.src=src
 })
}
async function go(i){
 if(i==null||!P||!P.images[i])return;
 if(P.images[i].state==='stale'){toast('该图片与原记录不一致，已跳过。请恢复原图后重新打开项目。',true);return}
 await flush();
 pointEpoch++;pointPending=0;pointSlots.clear();pointMarkers=[];
 const [f,pic]=await Promise.all([api('frame',{i}),loadImage('/image/'+P.key+'/'+i)]);
 F=f;img=pic;items=clone(F.draft??F.objects);sel=items.length?0:-1;past=[];future=[];drag=null;hidden=false;draftPts=[];picked.clear();autoFit=true;hover=-1;hideMenu();
 if(P.images[i])P.images[i].suspect=F.suspect??null;
 if(!P.categories.includes(cat))cat=P.categories[0]||'';
 if(tool==='point'){}
 else if(sel>=0){cat=items[0].category;setTool('select')}
 else if(tool==='select')setTool('rect');
 updateHover(-1);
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
 if(pointPromises.size){status('等待点选结果返回后保存…',true);await Promise.allSettled([...pointPromises])}
 if(!items.length&&F.state==='new'&&!confirm('确认本图没有目标，并作为空标注保存？'))return;
 const isRef=F.state==='reference';
 const current=F.index,index=order.indexOf(current),pool=order.slice(index+1).concat(order.slice(0,Math.max(0,index)));
 if(isRef&&!items.length)throw Error('请先恢复参考目标，或放弃草稿再移出参考。');
 await write(isRef?'reference':'confirm');
 if(dirty){status('保存期间有新修改，已保留为草稿，请再确认一次',true);return}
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
$('copyPrev').onclick=guard(async()=>{
 if(!F||F.index===0)return;
 if(draftPts.length)throw Error('请先完成或取消当前多边形。');
 if(items.length&&!confirm('用上一张已保存的标注替换当前画面标注？可撤销。'))return;
 const prev=await api('frame',{i:F.index-1});
 const srcItems=prev.objects.map(o=>({...clone(o),confidence:null}));
 if(!srcItems.length){toast('上一张没有已保存的目标。');return}
 replaceItems(srcItems);cat=items[0].category;setTool('select');drawPanel();
 toast('已复制上一张的 '+srcItems.length+' 个目标，确认后才会导出。')
});
$('history').onclick=guard(async()=>{
 if(!F)return;
 await flush();
 const h=await api('history',{i:F.index});
 renderHistory(h);
 modal('histModal');
});
function fmtTime(t){const d=new Date(t*1000);return d.toLocaleString('zh-CN',{month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit'})}
function renderHistory(h){
 $('histList').innerHTML=h.revisions.map((r,idx)=>'<div class="histrow"><span class="meta">v'+r.version+'</span><span class="'+r.state+'">'+(labels[r.state]||r.state)+'</span><span>'+r.count+' 个目标</span><span class="dim">'+fmtTime(r.created)+'</span><span class="flex"></span><button type="button" class="small" data-rev="'+r.id+'" data-v="'+r.version+'"'+(idx===0?' disabled':'')+'>'+(idx===0?'当前':'恢复')+'</button></div>').join('')||'<div class="blank">暂无历史版本。确认保存、设为参考或恢复预测后会生成记录。</div>';
}
$('histList').onclick=guard(async e=>{
 const b=e.target.closest('[data-rev]');if(!b||b.disabled||!F)return;
 const rev=+b.dataset.rev;
 if(!confirm('恢复到 v'+b.dataset.v+'？当前内容会作为新版本保留在历史中。'))return;
 const r=await api('revert',{i:F.index,version:F.version,rev});
 accept(r);past=[];future=[];
 $('histModal').close();drawPanel();status('已恢复到 v'+b.dataset.v+' 并同步导出');
 if(F.export_error)throw Error(F.export_error);
});
$('manageCats').onclick=guard(async()=>{
 if(!P)return;
 await flush();
 $('catNote').textContent='';renderCats();modal('catModal');
});
function renderCats(){
 const counts=P.counts||{};
 $('catList').innerHTML=P.categories.map(c=>'<div class="catrow"><input value="'+enc(c)+'" maxlength="128" aria-label="类别名"><span class="dim">'+(counts[c]||0)+' 个</span><button type="button" class="small" data-save="'+enc(c)+'">保存</button></div>').join('')||'<div class="blank">暂无类别。</div>';
}
$('catList').onclick=guard(async e=>{
 const b=e.target.closest('[data-save]');if(!b)return;
 const old=b.dataset.save,name=b.closest('.catrow').querySelector('input').value.trim();
 if(!name||name===old)return;
 if(P.categories.includes(name)&&!confirm('“'+old+'”将合并到已有类别“'+name+'”，相关标注与导出编号都会更新。继续吗？'))return;
 const r=await api('rename',{old,new:name});
 Object.assign(P,r);
 if(cat===old)cat=name;
 if(!P.categories.includes(cat))cat=P.categories[0]||'';
 const f=await api('frame',{i:F.index});
 F=f;items=clone(F.draft??F.objects);sel=items.length?Math.min(Math.max(0,sel),items.length-1):-1;past=[];future=[];picked.clear();dirty=false;
 drawQueue(true);drawPanel();paint();renderCats();
 const msg='已'+(r.merged?'合并':'重命名')+' '+r.changed+' 张图片的标注'+(r.exported?'，并重新导出 '+r.exported+' 张':'');
 status(msg);$('catNote').textContent=msg;
 const dlg=$('catModal');
 if(r.export_error){let a=dlg.querySelector('.error');if(!a){a=document.createElement('div');a.className='error';dlg.append(a)}a.textContent=r.export_error}
});
async function cutBoxes(every){
 status('DINO 正在提取轮廓…',true);
 const keep=items.filter((o,i)=>o.shape_type!=='rectangle'||(!every&&sel!==i));
 const boxes=items.filter((o,i)=>o.shape_type==='rectangle'&&(every||sel===i));
 const out=(await api('cut',{i:F.index,objects:boxes})).objects;
 if(!out.length)throw Error('未能提取出轮廓，请单独调整选框后再试。');
 replaceItems(keep.concat(out));setTool('select')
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
 $('helpText').textContent=v==='poly'?'单击添加顶点　Enter 闭合　Esc 取消':v==='point'?'点击目标抠轮廓 · 点已有目标替换 · Alt+点击新增':v==='smart'?'拖动框选后自动抠图　滚轮缩放':v==='select'?'双击多边形边加点　右键更多操作　滚轮缩放':'滚轮缩放　空格拖动画布　A / D 切图';
 if(v!=='select'&&hover>=0){hover=-1;$('tip').hidden=true}
 if(P)drawPanel();
 paint()
}
for(const b of all('[data-tool]'))b.onclick=()=>setTool(b.dataset.tool);
const snapshot=()=>({items:clone(items),sel});
function changed(before){
 if(before){past.push(before);if(past.length>60)past.shift();future=[]}
 dirty=true;hidden=false;$('hide').classList.remove('active');picked.clear();
 if(hover>=0){hover=-1;$('tip').hidden=true}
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
$('hide').onclick=()=>{hidden=!hidden;$('hide').classList.toggle('active',hidden);if(hidden)updateHover(-1);paint()};
function fit(){
 if(!img||!F)return;
 autoFit=true;
 const w=cv.clientWidth,h=cv.clientHeight;
 scale=Math.max(.01,Math.min((w-36)/F.width,(h-36)/F.height));ox=(w-scale*F.width)/2;oy=(h-scale*F.height)/2;paint()
}
function zoom(factor,x=cv.clientWidth/2,y=cv.clientHeight/2){
 if(!img)return;
 autoFit=false;
 const base=Math.min(cv.clientWidth/F.width,cv.clientHeight/F.height);
 const target=clamp(scale*factor,base*.18,base*18);
 ox=x-(x-ox)*target/scale;oy=y-(y-oy)*target/scale;scale=target;paint()
}
$('fit').onclick=fit;$('pixel').onclick=()=>{pixel=!pixel;drawPanel();paint()};
$('zoomIn').onclick=()=>zoom(1.25);$('zoomOut').onclick=()=>zoom(.8);
cv.onwheel=e=>{e.preventDefault();if(!drag)zoom(e.deltaY<0?1.16:1/1.16,e.offsetX,e.offsetY)};
new ResizeObserver(()=>{
 const d=window.devicePixelRatio||1;
 cv.width=Math.round(cv.clientWidth*d);cv.height=Math.round(cv.clientHeight*d);ctx.setTransform(d,0,0,d,0,0);
 if(autoFit)fit();else paint()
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
function drawTag(o,c){
 let text=o.category+(o.confidence==null?'':' '+o.confidence.toFixed(2));
 if(text.length>20)text=text.slice(0,19)+'…';
 ctx.font='600 11px "Segoe UI","Microsoft YaHei",sans-serif';
 const tw=ctx.measureText(text).width;
 let x=o.bbox[0]*scale+ox,y=o.bbox[1]*scale+oy-16;
 if(y<4)y=o.bbox[1]*scale+oy+3;
 x=clamp(x,4,Math.max(4,cv.clientWidth-tw-14));
 ctx.fillStyle=c+'eb';ctx.fillRect(x,y,tw+10,15);
 ctx.fillStyle='#10202f';ctx.textBaseline='middle';ctx.fillText(text,x+5,y+8);ctx.textBaseline='alphabetic';
}
function paint(){
 ctx.clearRect(0,0,cv.clientWidth,cv.clientHeight);
 if(!img||!F)return;
 ctx.imageSmoothingEnabled=!pixel;
 ctx.drawImage(img,ox,oy,F.width*scale,F.height*scale);
 $('zoom').textContent=Math.round(scale*100)+'%';
 for(const m of pointMarkers){
  const sx=ox+m.x*scale,sy=oy+m.y*scale;
  ctx.beginPath();ctx.arc(sx,sy,11,0,Math.PI*2);ctx.strokeStyle='#ffffff';ctx.lineWidth=4;ctx.stroke();
  ctx.strokeStyle='#2a59d8';ctx.lineWidth=2.5;ctx.stroke();
  ctx.beginPath();ctx.arc(sx,sy,2.5,0,Math.PI*2);ctx.fillStyle='#2a59d8';ctx.fill();
 }
 if(hidden)return;
 const orderIdx=items.map((_,i)=>i).sort((a,b)=>(a===sel)-(b===sel));
 for(const i of orderIdx){
  const o=items[i],c=color(o.category),p=objectPath(o),hot=i===hover&&i!==sel;
  ctx.fillStyle=c+(o.shape_type==='polygon'?'35':i===sel?'17':hot?'28':'06');ctx.fill(p);
  ctx.lineWidth=3.2;ctx.strokeStyle='#15233290';ctx.stroke(p);
  ctx.lineWidth=i===sel?2:hot?2.6:1.6;ctx.strokeStyle=c;ctx.stroke(p);
  drawTag(o,c);
  if(i===sel&&tool==='select'){
    let last;
    for(const h of handles(o)){
      if(last&&o.shape_type==='polygon'&&nearby(last,h))continue;
      handlePoint(h,c);last=h;
    }
  }
 }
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
function hitsAt(x,y){
 return items.map((o,i)=>({o,i,area:(o.bbox[2]-o.bbox[0])*(o.bbox[3]-o.bbox[1])})).filter(({o})=>{
  ctx.save();ctx.resetTransform();const hit=ctx.isPointInPath(objectPath(o),x,y);ctx.restore();return hit
 }).sort((a,b)=>a.area-b.area)
}
function updatePointStatus(){
 if(pointPending>0)status('正在点选抠图… '+pointPending+' 个处理中（可继续点击）',true);
 else if(F)status(dirty?'草稿未确认 · Ctrl+S 保存，Enter 确认并下一张':'点选完成');
}
async function waitPoints(){
 while(pointPromises.size){status('等待点选结果返回后保存…',true);await Promise.allSettled([...pointPromises])}
}
function startPointCut(e){
 const frameIdx=F.index,key=P.key,ep=pointEpoch;
 const pt=point(e),px=pt[0],py=pt[1],forceAdd=!!e.altKey;
 const hitIdx=forceAdd?-1:(hitsAt(e.offsetX,e.offsetY)[0]?.i??-1);
 const targetObj=hitIdx>=0?items[hitIdx]:null;
 const useCat=(targetObj?targetObj.category:cat)||P.categories[0]||'';
 if(!useCat){$('addClass').click();return}
 const slotKey=hitIdx,seq=++pointSeq;
 if(hitIdx>=0)pointSlots.set(slotKey,seq);
 pointMarkers.push({seq,x:px,y:py});pointPending++;updatePointStatus();paint();
 const task=(async()=>{
  try{
   const r=await api('point_cut',{i:frameIdx,x:px,y:py,category:useCat});
   if(ep!==pointEpoch||!P||P.key!==key||!F||F.index!==frameIdx)return;
   if(hitIdx>=0&&pointSlots.get(slotKey)!==seq)return;
   const obj=clone(r.object);obj.confidence=null;
   const before=snapshot();
   if(targetObj){
    obj.category=targetObj.category;
    const pos=items.indexOf(targetObj);
    if(pos>=0)items[pos]=obj;else items.push(obj);
    sel=pos>=0?pos:items.length-1;
   }else{
    items.push(obj);sel=items.length-1;
   }
   cat=obj.category;changed(before);
  }catch(ex){
   if(ep===pointEpoch&&P&&P.key===key&&F&&F.index===frameIdx){toast(ex.message,true);status('点选未成功：'+ex.message,true)}
  }finally{
   pointPending=Math.max(0,pointPending-1);
   pointMarkers=pointMarkers.filter(m=>m.seq!==seq);
   if(hitIdx>=0&&pointSlots.get(slotKey)===seq)pointSlots.delete(slotKey);
   updatePointStatus();paint();
  }
 })();
 pointPromises.add(task);
 task.then(()=>pointPromises.delete(task),()=>pointPromises.delete(task));
}
function handleHit(pt,o){
 if(!o)return -1;
 let h=-1,distance=8;
 handles(o).forEach(([x,y],i)=>{
  const d=Math.hypot(x-pt[0],y-pt[1])*scale;
  if(d<distance){distance=d;h=i}
 });
 return h;
}
function nearestEdge(o,pt){
 const pts=o.segmentation;let best=null;
 for(let i=0;i<pts.length;i++){
  const a=pts[i],b=pts[(i+1)%pts.length],dx=b[0]-a[0],dy=b[1]-a[1],len=dx*dx+dy*dy;
  const t=len?clamp(((pt[0]-a[0])*dx+(pt[1]-a[1])*dy)/len,0,1):0;
  const q=[a[0]+dx*t,a[1]+dy*t],d=Math.hypot(q[0]-pt[0],q[1]-pt[1])*scale;
  if(d<=8&&(!best||d<best.d))best={d,i:i,q};
 }
 return best;
}
function insertVertex(i,pt){
 const o=items[i];if(!o||o.shape_type!=='polygon')return;
 if(handleHit(pt,o)>=0)return;
 const near=nearestEdge(o,pt);if(!near)return;
 const before=snapshot();o.segmentation.splice(near.i+1,0,near.q);o.bbox=boxOf(o.segmentation);o.confidence=null;sel=i;cat=o.category;changed(before);setTool('select');
}
function updateHover(i,x,y){
 if(hover!==i){hover=i;paint()}
 const tip=$('tip');
 if(i<0||i>=items.length||hidden||drag){tip.hidden=true;return}
 const o=items[i];
 tip.textContent=o.category+' · '+Math.round(o.bbox[2]-o.bbox[0])+'×'+Math.round(o.bbox[3]-o.bbox[1])+' px';
 tip.hidden=false;
 const st=$('stage');
 tip.style.left=clamp(x+14,4,Math.max(4,st.clientWidth-tip.offsetWidth-4))+'px';
 tip.style.top=clamp(y+14,4,Math.max(4,st.clientHeight-tip.offsetHeight-4))+'px';
}
cv.onpointerdown=e=>{
 if(!img||busy||drag||e.button===2)return;
 hideMenu();
 cv.setPointerCapture(e.pointerId);
 if(space||e.button===1){drag={kind:'pan',x:e.offsetX-ox,y:e.offsetY-oy};autoFit=false;updateHover(-1);return}
 if(tool==='point'){
  if(e.button!==0)return;
  if(!F||F.state==='stale'){toast('该图片与原记录不一致，无法点选。',true);return}
  if(e.offsetX<ox||e.offsetY<oy||e.offsetX>=ox+scale*F.width||e.offsetY>=oy+scale*F.height)return;
  startPointCut(e);
  return
 }
 if(hidden){toast('按 H 恢复标注后再编辑。');return}
 const pt=point(e);
 if(tool==='select'){
  const h=sel>=0?handleHit(pt,items[sel]):-1;
  if(e.altKey){
   if(h>=0&&items[sel].shape_type==='polygon'){
    if(items[sel].segmentation.length<=3){toast('多边形至少需要三个顶点。');return}
    const before=snapshot();items[sel].segmentation.splice(h,1);items[sel].bbox=boxOf(items[sel].segmentation);items[sel].confidence=null;changed(before)
   }
   return
  }
  if(h<0)sel=hitsAt(e.offsetX,e.offsetY)[0]?.i??-1;
  if(sel>=0){cat=items[sel].category;drag={kind:'edit',before:snapshot(),h,a:pt};updateHover(-1)}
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
 if(!drag){
  if(tool==='select'&&!hidden&&img)updateHover(hitsAt(e.offsetX,e.offsetY)[0]?.i??-1,e.offsetX,e.offsetY);
  else if(hover>=0)updateHover(-1);
  return
 }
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
cv.onpointerleave=()=>{updateHover(-1);$('coords').textContent=''};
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
cv.ondblclick=e=>{
 if(!img||busy||hidden||tool!=='select'||drag)return;
 hideMenu();
 const i=hitsAt(e.offsetX,e.offsetY)[0]?.i??-1;
 if(i>=0)insertVertex(i,point(e));
};
cv.oncontextmenu=e=>{
 e.preventDefault();hideMenu();
 if(!img||busy||hidden||tool!=='select')return;
 const pt=point(e),hitI=hitsAt(e.offsetX,e.offsetY)[0]?.i??-1,menu=[];
 if(hitI>=0){
  sel=hitI;cat=items[sel].category;
  const o=items[sel];
  menu.push({label:'删除目标',action:()=>$('del').click()});
  menu.push({label:'改为当前类别 “'+cat+'”',action:()=>$('reclass').click(),disabled:!cat||o.category===cat});
  if(o.shape_type==='rectangle')menu.push({label:'转为精细轮廓',action:()=>$('cut').click()});
  if(o.shape_type==='polygon'){
   const v=handleHit(pt,o),near=nearestEdge(o,pt);
   menu.push({label:'在边上添加顶点',disabled:!near,action:()=>insertVertex(hitI,pt)});
   menu.push({label:'删除此顶点',disabled:v<0||o.segmentation.length<=3,action:()=>{
    const before=snapshot();const cur=items[hitI];cur.segmentation.splice(v,1);cur.bbox=boxOf(cur.segmentation);cur.confidence=null;changed(before)
   }});
  }
 }else{
  menu.push({label:'复制上一张标注',disabled:F.index===0,action:()=>$('copyPrev').click()});
  menu.push({label:'恢复模型预测',disabled:!F.initial,action:()=>$('reset').click()});
  menu.push({label:'清空本图',disabled:!items.length,action:()=>$('clear').click()});
 }
 drawPanel();paint();
 openMenu(e.clientX,e.clientY,menu);
};
$('keys').onclick=()=>message('快捷键','V　选择、移动、拖动定位点\nW　矩形框　　 Q　点选自动抠图\nP　多边形　　 S　智能抠图\n点选工具：点空白用当前类别新增；点已有目标替换轮廓；Alt+点击强制新增实例\n1–9　切换类别　　 Delete　删除目标\nA / D　上一张 / 下一张\nEnter　闭合多边形或确认并切图（自动等待在途点选）\nCtrl + S　保存并确认本图\nCtrl + Z / Y　撤销 / 重做\nH　隐藏或显示标注　　 F　适应画布\n空格 + 拖动　平移　　 鼠标滚轮　缩放\n选择工具：双击多边形边添加顶点\nAlt + 点击顶点 或 右键菜单　删除顶点\n右键　目标与画布操作菜单　　?　打开本帮助\nEsc　取消当前绘制');
document.addEventListener('keydown',e=>{
 if(busy||!F||document.querySelector('dialog[open]')||/INPUT|SELECT|TEXTAREA/.test(e.target.tagName))return;
 const k=e.key.toLowerCase();
 if(k==='escape'){hideMenu();abortDraw();return}
 if(!menuEl.hidden){hideMenu();return}
 if(drag)return;
 if(k===' '){e.preventDefault();space=true;cv.style.cursor='grab';return}
 if(e.repeat||e.altKey||e.metaKey)return;
 if(e.ctrlKey){
  if(!['z','s','y'].includes(k))return;
  e.preventDefault();$(({z:'undo',y:'redo',s:'save'})[k]).click();return
 }
 if(k==='?'){e.preventDefault();$('keys').click();return}
 const id={a:'prev',d:'next',h:'hide',f:'fit',delete:'del',enter:'confirm'}[k];
 if(id){e.preventDefault();$(id).click();return}
 if('123456789'.includes(k)&&P.categories[+k-1]){cat=P.categories[+k-1];drawPanel();paint();return}
 const mode={v:'select',w:'rect',q:'point',s:'smart',p:'poly'}[k];if(mode)setTool(mode)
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
function setReportMsg(text,kind){
 const el=$('reportMsg');el.hidden=!text;el.className=kind||'';el.textContent=text||''
}
function renderReport(r){
 const s=r.summary||{};
 $('reportSummary').textContent='共 '+(s.total??0)+' 张 · 已确认 '+(s.reviewed??0)+' / '+(s.reviewable??0)+'（'+(s.review_percent??0)+'%） · 待复核 '+(s.pending??0)+' · 疑点 '+(s.suspect_frames??0)+'（高优先 '+(s.suspect_high_priority??0)+'）';
 $('reportPreview').textContent=r.markdown||''
}
async function showReport(){
 if(!P){showProject();return}
 await flush();
 setReportMsg('');$('reportSummary').textContent='';$('reportPreview').textContent='正在生成…';$('reportExport').disabled=true;
 modal('reportModal');
 try{
  const r=await api('report');renderReport(r);$('reportExport').disabled=false
 }catch(ex){$('reportPreview').textContent='';setReportMsg(ex.message,'err');status('进度清单生成失败',true)}
}
$('report').onclick=guard(showReport);
$('reportExport').onclick=guard(async()=>{
 setReportMsg('');
 try{
  const r=await api('report_export');renderReport(r);
  setReportMsg('已导出：\n'+r.paths.markdown+'\n'+r.paths.json,'ok');toast('进度与交接清单已导出')
 }catch(ex){setReportMsg(ex.message,'err');status('清单导出失败',true)}
});
function showEval(r){
 const p=x=>(x*100).toFixed(2)+'%';
 const metric=r.task==='detection'?'bbox_miou':'mask_miou',desc=metric==='bbox_miou'?'框 IoU':'Mask IoU';
 message('模型评测 · '+r.evaluated_images+' 张','原始自动预测与同名 ISAT 真值对比，排除当前参考帧。\n\n类别平均 '+desc+'　'+p(r['overall_'+metric])+'\n平均 F1@0.5　'+p(r.overall_f1_50)+'\n\n'+Object.entries(r.per_category).map(([k,v])=>k+'　'+desc+' '+p(v[metric])+'　F1 '+p(v.f1_50)+'\nTP '+v.tp+'　FP '+v.fp+'　FN '+v.fn).join('\n\n'));
}
$('eval').onclick=async()=>{
 if(!P||evalBusy)return;
 try{await flush()}catch(ex){toast(ex.message,true);return}
 evalBusy=true;status('正在计算评测指标…',true);
 try{
  let r=await api('gt');
  while(r.running){
   await new Promise(res=>setTimeout(res,350));
   r=await api('gt_status');
   if(r.running)status('正在计算评测指标… '+(r.elapsed||0)+' 秒',true);
  }
  if(r.error)throw Error(r.error);
  showEval(r.report);status('评测完成');
 }catch(ex){toast(ex.message,true);status('评测未完成',true)}
 finally{evalBusy=false}
};
$('run').onclick=guard(async()=>{
 if(!P){showProject();return}
 await flush();
 const n=k=>P.images.filter(r=>r.state===k).length;
 $('summary').textContent='参考 '+n('reference')+' 张　未处理 '+n('new')+' 张　自动结果 '+n('auto')+' 张'+(n('stale')?'　变动跳过 '+n('stale')+' 张':'');
 $('runTip').textContent=n('reference')?P.out:'请先绘制目标或导入 ISAT 框，再点击“设为参考帧”。';
 $('start').disabled=!n('reference')||!(n('auto')+n('new'));
 $('runForm').elements.scope.value=n('auto')?(n('new')?'remaining':'rerun'):'trial';
 modal('runModal')
});
function updateProgress(j){
 $('jobTitle').textContent='自动标注　'+j.done+' / '+j.total;
 const eta=j.running&&j.done>=2&&j.elapsed>0?' · 预计剩余 '+Math.max(1,Math.round(j.elapsed/j.done*(j.total-j.done)))+' 秒':'';
 const failed=j.failed?' · 失败 '+j.failed:'';
 $('jobName').textContent=j.message+'　'+j.elapsed+' 秒'+failed+eta;
 $('jobBar').style.width=100*j.done/Math.max(j.total,1)+'%';
}
async function poll(){
 try{
  const j=await api('status');updateProgress(j);applyPreload(j.preload);
  if(j.running){jobTimer=setTimeout(poll,420);return}
  const previous=P.images;
  Object.assign(P,await api('list'));
  if(j.done){
    calcOrder();
    const target=F&&order.includes(F.index)?F.index:(order.find(i=>P.images[i].state==='auto'&&P.images[i].version!==previous[i]?.version)??j.first??order[0]);
    if(target!=null)await go(target)
  }
  $('progressModal').close();
  drawQueue(true);
  const avg=j.done?Math.round(j.elapsed/j.done*10)/10:0;
  const msg=(j.stopped?'已停止':'已完成')+' '+j.done+' 张 · '+j.elapsed+' 秒'+(j.done?'（平均 '+avg+' 秒/张）':'')+(j.failed?' · 失败 '+j.failed+' 张':'');
  const notes=[j.error,j.errors?.length?'失败明细：\n'+j.errors.join('\n'):''].filter(Boolean);
  if(notes.length){message(j.error?'任务提示':'部分图片处理失败',notes.join('\n\n'));status(j.stopped?'已停止，已有进度已保留':'部分图片失败，其余已保留',true)}
  else{status(msg);toast(msg)}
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
  applyPreload(info.status);
  let last=null;
  for(const k of ['dino-v14','dino-v13','dino-v12','dino-v11']){try{last=JSON.parse(localStorage.getItem(k));if(last?.source)break}catch{}}
  if(last?.source)await openProject(last.source,last.out,last.task);
  else if(info.source)await openProject(info.source);
  else showProject()
 }catch(e){showProject();toast(e.message,true)}
}
init();
