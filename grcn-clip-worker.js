/* GRCN basic clip renderer: local single-thread FFmpeg WASM, no AI. */
'use strict';
const routes=[
  'https://cdn.jsdelivr.net/npm/@ffmpeg/core@0.12.10/dist/umd',
  'https://unpkg.com/@ffmpeg/core@0.12.10/dist/umd'
];
const status=message=>self.postMessage({type:'status',message});
let core=null,tail=[],stage='load';
async function fetchAsset(url){
  const ac=new AbortController(),timer=setTimeout(()=>ac.abort(),90000);
  try{const r=await fetch(url,{credentials:'omit',referrerPolicy:'no-referrer',signal:ac.signal});if(!r.ok)throw Error('HTTP '+r.status);return await r.arrayBuffer()}finally{clearTimeout(timer)}
}
async function loadCore(){
  let errors=[];
  for(const route of routes){
    let scriptURL;
    try{
      status('首次加载本地剪辑引擎：'+new URL(route).hostname);
      const js=await fetchAsset(route+'/ffmpeg-core.js');
      const wasm=await fetchAsset(route+'/ffmpeg-core.wasm');
      if(new Uint8Array(wasm,0,4).join(',')!=='0,97,115,109')throw Error('无效 WASM 核心');
      scriptURL=URL.createObjectURL(new Blob([js],{type:'text/javascript'}));
      importScripts(scriptURL);
      if(typeof self.createFFmpegCore!=='function')throw Error('剪辑引擎入口不存在');
      core=await self.createFFmpegCore({wasmBinary:wasm,mainScriptUrlOrBlob:scriptURL+'#'+btoa(JSON.stringify({wasmURL:route+'/ffmpeg-core.wasm',workerURL:''}))});
      core.setLogger(({message})=>{tail.push(String(message));if(tail.length>16)tail.shift()});
      core.setProgress(({time})=>{if(stage==='encode'&&Number.isFinite(time))self.postMessage({type:'progress',seconds:time/1000000})});
      return;
    }catch(e){errors.push(new URL(route).hostname+': '+e.message);if(core)throw e}
    finally{if(scriptURL)URL.revokeObjectURL(scriptURL)}
  }
  throw Error('剪辑引擎加载失败：'+errors.join('；'));
}
function command(which,args){
  tail=[];let code;
  try{core.setTimeout(-1);code=core[which](...args);if(code!==0&&core.ret!==0)throw Error(which+' 失败：'+tail.join('\n').slice(-1200))}
  finally{core.reset()}
}
function probe(name){
  const out=name+'.json';command('ffprobe',['-v','error','-show_streams','-show_format','-of','json','-o',out,name]);
  const info=JSON.parse(new TextDecoder().decode(core.FS.readFile(out)));core.FS.unlink(out);return info;
}
function buildFilters(clips,hasAudio){
  const n=clips.length,f=[],inputs=[];
  // Split once, then trim each branch on the original media timeline.
  if(n>1){f.push('[0:v:0]split='+n+clips.map((_,i)=>'[vin'+i+']').join(''));if(hasAudio)f.push('[0:a:0]asplit='+n+clips.map((_,i)=>'[ain'+i+']').join(''))}
  clips.forEach((c,i)=>{
    const start=c.start.toFixed(6),end=c.end.toFixed(6);
    f.push((n>1?'[vin'+i+']':'[0:v:0]')+'trim=start='+start+':end='+end+',setpts=PTS-STARTPTS,scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p[v'+i+']');
    inputs.push('[v'+i+']');
    if(hasAudio){f.push((n>1?'[ain'+i+']':'[0:a:0]')+'atrim=start='+start+':end='+end+',asetpts=PTS-STARTPTS,aresample=48000[a'+i+']');inputs.push('[a'+i+']')}
  });
  if(n>1)f.push(inputs.join('')+'concat=n='+n+':v=1:a='+(hasAudio?1:0)+'[vout]'+(hasAudio?'[aout]':''));
  return {filter:f.join(';'),video:n>1?'[vout]':'[v0]',audio:hasAudio?(n>1?'[aout]':'[a0]'):null};
}
self.onmessage=async({data})=>{
  if(stage!=='load')return;
  try{
    const file=data.file,clips=data.clips;
    if(!(file instanceof Blob)||file.size>100*1024*1024||!Array.isArray(clips)||!clips.length||clips.length>40)throw Error('剪辑素材或片段数超出本机限制（100MB、40段）');
    const target=clips.reduce((n,c,i)=>{if(!Number.isFinite(c.start)||!Number.isFinite(c.end)||c.start<0||c.end-c.start<.05||(i&&c.start<clips[i-1].end-.00001))throw Error('无效剪辑区间');return n+c.end-c.start},0);
    await loadCore();stage='probe';status('读取原始视频和音频轨道');
    core.FS.writeFile('source',new Uint8Array(await file.arrayBuffer()));
    const info=probe('source'),video=info.streams.find(x=>x.codec_type==='video'),audio=info.streams.find(x=>x.codec_type==='audio'),duration=Number(info.format.duration);
    if(!video||!Number.isFinite(duration)||clips.at(-1).end>duration+.2)throw Error('无法核实原视频时长或剪辑区间');
    if(duration>180.5)throw Error('本机剪辑测试版限3分钟源视频');
    const f=buildFilters(clips,!!audio);
    stage='encode';status('正在剪掉所选区间并拼接画面与原声');
    const args=['-hide_banner','-y','-i','source','-filter_complex',f.filter,'-map',f.video];
    if(f.audio)args.push('-map',f.audio,'-c:a','aac','-b:a','192k');else args.push('-an');
    args.push('-c:v','libx264','-preset','ultrafast','-crf','19','-pix_fmt','yuv420p','-fps_mode','vfr','-threads','1','-movflags','+faststart','cut.mp4');
    command('exec',args);
    stage='verify';status('检查 MP4 时长、画面和原声音轨');
    const result=probe('cut.mp4'),v=result.streams.find(x=>x.codec_type==='video'),a=result.streams.find(x=>x.codec_type==='audio'),seconds=Number(result.format.duration);
    if(!v||v.codec_name!=='h264'||(audio&&(!a||a.codec_name!=='aac'))||!Number.isFinite(seconds)||Math.abs(seconds-target)>.25)throw Error('成品音轨、编码或时长校验失败；未提供可能错位的成品');
    const bytes=core.FS.readFile('cut.mp4');if(!bytes.length)throw Error('成品文件为空');
    const buffer=bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength);
    stage='done';self.postMessage({type:'done',buffer,seconds,hasAudio:!!a,width:v.width,height:v.height},[buffer]);
  }catch(e){stage='error';self.postMessage({type:'error',message:String(e?.message||e)})}
};
