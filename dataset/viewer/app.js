(() => {
 'use strict';
 const el = id => document.getElementById(id), rawVideo = el('raw-video'), cutVideo = el('cut-video');
 let data=null, episode=0, raw=0, mode='raw', field='action', playing=false, loadId=0, playId=0, seams=[], animation=null, gestureViews=[];
 async function api(url) { const response=await fetch(url);const result=await response.json();if(!response.ok)throw Error(result.error || '读取失败');return result; }
 function error(exc) {stop();el('error').hidden=false;el('error').textContent=exc.message;}
 function stop() {
  ++playId;playing=false;rawVideo.pause();cutVideo.pause();el('play').textContent='播放';
  if(animation!==null){if(animation.video)animation.video.cancelVideoFrameCallback(animation.id);else cancelAnimationFrame(animation.id);}animation=null;
 }
 function seek(video, time) {if(video.readyState>=1 && Math.abs(video.currentTime-time)>.005)video.currentTime=time;}
 function metadataReady(video) {
  if(video.readyState>=1)return Promise.resolve();
  return new Promise((resolve,reject)=>{
   const clean=()=>{video.removeEventListener('loadedmetadata',ready);video.removeEventListener('error',failed);video.removeEventListener('emptied',failed);};
   const ready=()=>{clean();resolve();},failed=()=>{clean();reject(Error('视频尚未就绪'));};
   video.addEventListener('loadedmetadata',ready);video.addEventListener('error',failed);video.addEventListener('emptied',failed);
  });
 }
 const format = x => x===null ? '—' : x.toFixed(3);
 function gestureTracks() {
  el('gestures').replaceChildren();gestureViews=[];
  for(const arm of data.arm_order) {
   const name=data.arm_order.length===1?'控制手':arm==='left'?'左手':'右手';
   const row=document.createElement('div'), header=document.createElement('div'), label=document.createElement('span'), badge=document.createElement('span');
   row.className='cv-gesture-row';header.className='cv-gesture-header';label.textContent=name;badge.className='cv-gesture-badge';header.append(label,badge);
   const track=document.createElement('div'), marker=document.createElement('i');track.className='cv-gesture-track';
   track.tabIndex=0;track.setAttribute('role','slider');track.setAttribute('aria-label',name+'手势，按原始帧定位');track.setAttribute('aria-valuemin','1');track.setAttribute('aria-valuemax',data.rows.length);
   for(const segment of FrameMetrics.gestureSegments(data.rows,arm)) {
    const block=document.createElement('span');block.className='cv-gesture-segment';block.dataset.tone=segment.gesture.tone;
    block.style.width=(100*(segment.end-segment.start)/data.rows.length)+'%';block.title=`${name} · 原始第 ${segment.start+1}–${segment.end} 帧 · ${segment.gesture.detail}`;
    const text=document.createElement('span');text.textContent=segment.gesture.label;block.append(text);track.append(block);
   }
   marker.className='cv-gesture-marker';marker.setAttribute('aria-hidden','true');track.append(marker);
   track.onclick=e=>{const bounds=track.getBoundingClientRect();stop();mode='raw';raw=Math.max(0,Math.min(data.rows.length-1,Math.floor((e.clientX-bounds.left)/bounds.width*data.rows.length)));render();};
   track.onkeydown=e=>{const targets={ArrowLeft:raw-1,ArrowRight:raw+1,Home:0,End:data.rows.length-1};if(!(e.key in targets))return;e.preventDefault();stop();mode='raw';raw=Math.max(0,Math.min(data.rows.length-1,targets[e.key]));render();};
   row.append(header,track);el('gestures').append(row);gestureViews.push({arm,name,badge,track,marker});
  }
 }
 function renderGestures() {
  for(const view of gestureViews) {
   const gesture=FrameMetrics.gesture(data.rows[raw],view.arm);
   view.badge.textContent=gesture.label;view.badge.dataset.tone=gesture.tone;view.badge.title=gesture.detail;
   view.track.setAttribute('aria-valuenow',raw+1);view.track.setAttribute('aria-valuetext',`原始第 ${raw+1} 帧，${gesture.label}`);
   view.marker.style.left=(100*(raw+.5)/data.rows.length)+'%';
  }
 }
 function tables() {
  const previous=FrameMetrics.predecessor(data.rows,data.frame_map,raw,mode), current=data.rows[raw];
  el('compare').textContent=previous===null ? `原始第 ${raw+1} 帧 · 无可比前帧` : `原始第 ${previous+1} 帧 → 第 ${raw+1} 帧`;
  el('tables').replaceChildren();
  for(const arm of data.arm_order) {
   const table=document.createElement('table'),caption=table.createCaption();caption.textContent=arm==='left'?'左臂':'右臂';
   const header=table.createTHead().insertRow();for(const label of ['字段','前一帧','当前帧','变化']) {const th=document.createElement('th');th.textContent=label;header.append(th);}
   const body=table.createTBody();
   for(const item of FrameMetrics.fields(data[field+'_names'],field,arm)) {
    const values=FrameMetrics.compare(current[field+'_recorded'],previous===null?null:data.rows[previous][field+'_recorded'],item);
    const row=body.insertRow();for(const value of [item.label,format(values.previous),format(values.current),(values.delta>0?'+':'')+format(values.delta)])row.insertCell().textContent=value;
    if(values.delta!==null&&Math.abs(values.delta)>=.0005)row.cells[3].className='cv-changed';
   }
   el('tables').append(table);
  }
  el('tables').classList.toggle('single',data.arm_order.length===1);
 }
 function render(seekMedia=true) {
  if(!data)return;
  const index=data.frame_map.indexOf(raw), removed=index<0, total=data.rows.length;
  el('raw-count').textContent=`${raw+1} / ${total} 帧`;el('cut-count').textContent=`${removed?'—':index+1} / ${data.frame_map.length} 帧`;
  el('raw-time').textContent=`${(raw/data.fps).toFixed(2)} / ${(total/data.fps).toFixed(2)} 秒`;
  el('cut-time').textContent=removed?'':`${(index/data.fps).toFixed(2)} / ${(data.frame_map.length/data.fps).toFixed(2)} 秒`;
  el('raw-empty').hidden=data.raw_available;el('cut-empty').hidden=!removed;cutVideo.style.visibility=removed?'hidden':'visible';
  el('map').textContent=`原始第 ${raw+1} 帧`+(removed?' · 已删除':` → 裁剪第 ${index+1} 帧`);
  el('map').setAttribute('aria-live',playing?'off':'polite');
  el('seek').value=raw;el('seek').setAttribute('aria-valuetext',`第 ${raw+1} 帧，${removed?'删除':'保留'}`);
  el('number-label').textContent=mode==='raw'?'原始帧':'裁剪帧';el('number').max=mode==='raw'?total:data.frame_map.length;el('number').value=mode==='raw'?raw+1:index+1;
  el('raw-mode').setAttribute('aria-pressed',mode==='raw');el('cut-mode').setAttribute('aria-pressed',mode==='cut');
  el('action').setAttribute('aria-pressed',field==='action');el('state').setAttribute('aria-pressed',field==='state');
  el('prev').disabled=mode==='raw'?raw===0:index===0;el('next').disabled=mode==='raw'?raw===total-1:index===data.frame_map.length-1;
  el('prev-seam').disabled=!seams.some(n=>n<raw);el('next-seam').disabled=!seams.some(n=>n>raw);
  el('play').disabled=mode==='raw'&&!data.raw_available;
  if(seekMedia) {if(data.raw_available)seek(rawVideo,data.raw_start_s+(raw+.5)/data.fps);if(!removed)seek(cutVideo,(index+.5)/data.fps);}
  renderGestures();tables();
 }
 function step(direction) {stop();if(mode==='raw')raw=Math.max(0,Math.min(data.rows.length-1,raw+direction));else{const index=data.frame_map.indexOf(raw);raw=data.frame_map[Math.max(0,Math.min(data.frame_map.length-1,index+direction))];}render();}
 function schedulePlayback(master) {
  animation=master.requestVideoFrameCallback ? {video:master,id:master.requestVideoFrameCallback(playback)} : {id:requestAnimationFrame(playback)};
 }
 function playback(_now, metadata) {
  animation=null;
  if(!playing)return;
  const master=mode==='raw'?rawVideo:cutVideo;
  const index=Math.floor(((metadata?.mediaTime??master.currentTime)-(mode==='raw'?data.raw_start_s:0))*data.fps+1e-4);
  const end=mode==='raw'?data.rows.length:data.frame_map.length;
  const next=mode==='raw'?Math.min(end-1,Math.max(0,index)):data.frame_map[Math.min(end-1,Math.max(0,index))];
  if(raw!==next) {raw=next;render(false);if(mode==='raw'){const j=data.frame_map.indexOf(raw);if(j>=0)seek(cutVideo,(j+.5)/data.fps);}else if(data.raw_available)seek(rawVideo,data.raw_start_s+(raw+.5)/data.fps);}
  if(master.ended||index>=end){stop();return;}schedulePlayback(master);
 }
 async function play() {
  if(playing){stop();return;}const index=data.frame_map.indexOf(raw);
  if(mode==='raw'&&raw===data.rows.length-1)raw=0;
  if(mode==='cut'&&index===data.frame_map.length-1)raw=data.frame_map[0];
  render();const master=mode==='raw'?rawVideo:cutVideo, request=++playId;master.playbackRate=Number(el('speed').value);
  playing=true;el('play').textContent='暂停';
  try{await metadataReady(master);if(request!==playId)return;render();await master.play();if(request!==playId)return;schedulePlayback(master);}catch(exc){if(request===playId)error(exc);}
 }
 async function select(number) {
  const request=++loadId;stop();data=null;el('content').hidden=true;el('error').hidden=true;
  rawVideo.removeAttribute('src');cutVideo.removeAttribute('src');rawVideo.load();cutVideo.load();
  try {
   const loaded=await api('/api/episode/'+number);if(request!==loadId)return;
   data=loaded;episode=number;raw=0;mode=data.raw_available?'raw':'cut';if(mode==='cut')raw=data.frame_map[0];
   document.querySelectorAll('#episodes button').forEach((b,i)=>{if(i===number)b.setAttribute('aria-current','page');else b.removeAttribute('aria-current');});
   seams=data.frame_map.filter((n,i)=>i===0?n>0:n>data.frame_map[i-1]+1);
   el('segments').replaceChildren();let start=0;
   for(let i=1;i<=data.rows.length;i++)if(i===data.rows.length||data.rows[i].keep!==data.rows[start].keep){const segment=document.createElement('span');segment.className=data.rows[start].keep?'keep':'cut';segment.style.flex=i-start;el('segments').append(segment);start=i;}
   el('kept-count').textContent=`保留 ${data.frame_map.length} 帧`;el('removed-count').textContent=`删除 ${data.rows.length-data.frame_map.length} 帧`;el('seek').max=data.rows.length-1;
   el('ticks').replaceChildren();for(const n of [1,Math.max(1,Math.round(data.rows.length/2)),data.rows.length]){const tick=document.createElement('span');tick.textContent=n+' 帧';el('ticks').append(tick);}
   gestureTracks();
   if(data.raw_available)rawVideo.src=`/media/${episode}/raw`;cutVideo.src=`/media/${episode}/processed`;
   el('content').hidden=false;render();
  }catch(exc){if(request===loadId)error(exc);}
 }
 el('prev').onclick=()=>step(-1);el('next').onclick=()=>step(1);el('play').onclick=play;
 el('speed').onchange=()=>{rawVideo.playbackRate=cutVideo.playbackRate=Number(el('speed').value);};
 el('seek').oninput=e=>{stop();mode='raw';raw=Number(e.target.value);render();};
 el('raw-mode').onclick=()=>{stop();mode='raw';render();};el('cut-mode').onclick=()=>{stop();mode='cut';if(!data.frame_map.includes(raw))raw=data.frame_map.find(n=>n>raw)??data.frame_map.at(-1);render();};
 function jump(){if(!el('number').reportValidity())return;stop();const n=el('number').valueAsNumber;raw=mode==='raw'?n-1:data.frame_map[n-1];render();}
 el('go').onclick=jump;el('number').onkeydown=e=>{if(e.key==='Enter')jump();};
 el('prev-seam').onclick=()=>{stop();raw=seams.filter(n=>n<raw).at(-1)??raw;render();};el('next-seam').onclick=()=>{stop();raw=seams.find(n=>n>raw)??raw;render();};
 el('action').onclick=()=>{field='action';render(false);};el('state').onclick=()=>{field='state';render(false);};
 rawVideo.onloadedmetadata=()=>render(!playing);cutVideo.onloadedmetadata=()=>render(!playing);
 for(const video of [rawVideo,cutVideo]) {
  video.onerror=()=>{if(data&&video.hasAttribute('src')&&video.error)error(Error('视频读取失败，请检查该版本的视频文件'));};
  video.onended=()=>{if(playing&&video===(mode==='raw'?rawVideo:cutVideo))stop();};
 }
 api('/api/manifest').then(manifest=>{el('task').textContent=manifest.task_id;el('version').textContent=manifest.version+(manifest.engineering_only?' · 工程测试':'');manifest.episodes.forEach((ep,i)=>{const b=document.createElement('button');b.textContent=`${i+1}. ${ep.key}`;b.onclick=()=>select(i);el('episodes').append(b);});if(manifest.episodes.length)return select(0);throw Error('没有可观看的示范');}).catch(error);
})();
