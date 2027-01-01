// GRCN browser subtitle generation. Model weights are downloaded, media stays in this worker.
const status=(message,progress)=>self.postMessage({type:'progress',message,progress});
function buildSegments(chunks,duration){
 const out=[];let cur=null;
 const flush=()=>{if(cur&&cur.en.trim()&&cur.end>cur.start)out.push(cur);cur=null};
 for(const c of chunks||[]){
  const en=String(c.text||'').trim(),ts=c.timestamp||[],a=Number(ts[0]),b=ts[1]==null?NaN:Number(ts[1]);
  if(!en||ts[0]==null||!Number.isFinite(a)||!Number.isFinite(b)||b<=a||a>=duration)continue;
  const start=Math.max(0,a),end=Math.min(duration,b);
  if(cur&&(start-cur.end>.7||end-cur.start>6||cur.en.length+en.length>95))flush();
  if(!cur)cur={start,end,en};else{cur.end=Math.max(cur.end,end);cur.en+=' '+en}
  if(/[.!?]$/.test(en)&&cur.end-cur.start>=.75)flush();
 }flush();return out;
}
function cleanChinese(text){return String(text||'').trim().replace(/^[\s，。]+|[，。、,.\s]+$/g,'').replace(/([\u3400-\u9fff])\s+([A-Za-z0-9])/g,'$1$2').replace(/([A-Za-z0-9])\s+([\u3400-\u9fff])/g,'$1$2').replace(/([\u3400-\u9fff])\s+(?=[\u3400-\u9fff])/g,'$1').replace(/\s*,\s*/g,'，')}
self.onmessage=async e=>{
 let asr=null,mt=null;
 try{
  const pcm=new Float32Array(e.data.pcm),duration=Math.min(Number(e.data.duration),pcm.length/16000);
  if(!pcm.length||!Number.isFinite(duration)||duration<=0)throw Error('音频为空');
  status('加载 AI 推理组件',8);
  const {pipeline,env}=await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1');
  env.allowLocalModels=false;env.useBrowserCache=true;
  if(env.backends?.onnx?.wasm){env.backends.onnx.wasm.numThreads=1;env.backends.onnx.wasm.proxy=false}
  const download=(name,base,span)=>p=>{if(p.status==='progress'&&Number.isFinite(p.progress))status(name+'：'+(p.file||'模型')+' '+Math.round(p.progress)+'%',base+span*p.progress/100)};
  status('加载英语听写模型',12);
  asr=await pipeline('automatic-speech-recognition','Xenova/whisper-tiny.en',{device:'wasm',dtype:'q8',progress_callback:download('听写模型',12,20)});
  status('正在识别英语及时间轴',34);
  let result;
  try{result=await asr(pcm,{return_timestamps:'word',chunk_length_s:25,stride_length_s:4})}
  catch(err){status('词级时间轴不可用，改用语句时间轴',35);result=await asr(pcm,{return_timestamps:true,chunk_length_s:25,stride_length_s:4})}
  const rows=buildSegments(result.chunks,duration);
  if(!rows.length)throw Error('没有识别到带有效时间轴的英语，请检查原音频');
  await asr.dispose();asr=null;status('已听写 '+rows.length+' 段，加载翻译模型',48);
  mt=await pipeline('translation','Xenova/opus-mt-en-zh',{device:'wasm',dtype:'q8',progress_callback:download('翻译模型',48,20)});
  const cues=[];
  for(let i=0;i<rows.length;i++){
   const r=rows[i];status('正在翻译 '+(i+1)+' / '+rows.length,68+30*i/rows.length);
   const output=await mt('>>cmn_Hans<< '+r.en,{max_new_tokens:160,num_beams:2});
   const zh=cleanChinese(output?.[0]?.translation_text);
   if(!zh)throw Error('第 '+(i+1)+' 段没有返回中文译文');
   cues.push({type:'spoken',start:r.start,end:r.end,zh,en:r.en});
  }
  self.postMessage({type:'done',cues});
 }catch(err){self.postMessage({type:'error',message:String(err?.message||err)})}
 finally{try{if(asr)await asr.dispose();if(mt)await mt.dispose()}catch{}}
};