// Local browser ASR only. Translation is a separate human-reviewed AI task.
const status=(message,progress)=>self.postMessage({type:'progress',message,progress});
function buildSegments(chunks,duration,wordLevel){
 const out=[];let cur=null;
 const flush=()=>{if(cur&&cur.en.trim()&&cur.end>cur.start)out.push(cur);cur=null};
 for(const c of chunks||[]){
  const en=String(c.text||'').trim(),ts=c.timestamp||[],a=Number(ts[0]),b=ts[1]==null?NaN:Number(ts[1]);
  if(!en||ts[0]==null||!Number.isFinite(a)||!Number.isFinite(b)||b<=a||a>=duration)continue;
  const start=Math.max(0,a),end=Math.min(duration,b);
  if(cur&&(!wordLevel||start-cur.end>.7||end-cur.start>6||cur.en.length+en.length>95))flush();
  if(!cur)cur={type:'spoken',start,end,en,zh:'',words:[]};else{cur.end=Math.max(cur.end,end);cur.en+=' '+en}
  if(wordLevel)cur.words.push({text:en,start,end,probability:null});
  if(!wordLevel||(/[.!?]$/.test(en)&&cur.end-cur.start>=.75))flush();
 }flush();return out;
}
self.onmessage=async e=>{
 let asr=null;
 try{
  const pcm=new Float32Array(e.data.pcm),duration=Math.min(Number(e.data.duration),pcm.length/16000);
  if(!pcm.length||!Number.isFinite(duration)||duration<=0)throw Error('音频为空');
  status('加载本机听写组件',8);
  const {pipeline,env}=await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1');
  env.allowLocalModels=false;env.useBrowserCache=true;
  if(env.backends?.onnx?.wasm){env.backends.onnx.wasm.numThreads=1;env.backends.onnx.wasm.proxy=false}
  status('加载英语 Whisper 模型',12);
  asr=await pipeline('automatic-speech-recognition','Xenova/whisper-tiny.en',{device:'wasm',dtype:'q8',progress_callback:p=>{if(p.status==='progress'&&Number.isFinite(p.progress))status('听写模型：'+(p.file||'模型')+' '+Math.round(p.progress)+'%',12+30*p.progress/100)}});
  status('正在听写英语（不调用翻译服务）',45);
  let result,wordLevel=true;
  try{result=await asr(pcm,{return_timestamps:'word',chunk_length_s:25,stride_length_s:4})}
  catch(err){wordLevel=false;status('词级时间轴不可用，改用语句时间轴',50);result=await asr(pcm,{return_timestamps:true,chunk_length_s:25,stride_length_s:4})}
  const rows=buildSegments(result.chunks,duration,wordLevel);if(!rows.length)throw Error('没有识别到有效时间轴');
  self.postMessage({type:'done',cues:rows,wordLevel});
 }catch(err){self.postMessage({type:'error',message:String(err?.message||err)})}
 finally{try{if(asr)await asr.dispose()}catch{}}
};