"""GRCN desktop ASR + local speaker diarization.
Python 3.10+; pip install faster-whisper 'pyannote.audio>=4,<5'.
Accept the Community-1 model terms on Hugging Face and use `hf auth login`
(or HF_TOKEN in your local environment). No paid inference API is used.
Usage: python grcn-transcribe.py video.mp4 [--num-speakers 2] [--no-vad]
Speaker labels are review metadata, never part of the displayed subtitles.
"""
import argparse
import gc
import json
import math
import os
import sys
from pathlib import Path


def transcribe(audio, args, device):
    from faster_whisper import WhisperModel
    compute = 'float16' if device == 'cuda' else 'int8'
    model = WhisperModel('large-v3', device=device, compute_type=compute)
    options = dict(language=args.language, task='transcribe', beam_size=5,
                   word_timestamps=True, vad_filter=not args.no_vad,
                   initial_prompt='Formula 1, George Russell, Mercedes, qualifying, Grand Prix, tyre, pit stop, safety car, DRS, power unit.')
    if not args.no_vad:
        options['vad_parameters'] = dict(threshold=args.vad_threshold)
    segments, info = model.transcribe(audio, **options)
    cues = []
    for seg in segments:
        text = seg.text.strip()
        if not text or not math.isfinite(seg.start) or not math.isfinite(seg.end) or seg.end <= seg.start:
            continue
        words = []
        for w in seg.words or []:
            p = float(w.probability) if w.probability is not None else None
            if p is not None and not math.isfinite(p):
                p = None
            words.append(dict(text=w.word, start=float(w.start), end=float(w.end),
                              probability=p, lowConfidence=p is not None and p < args.low_prob))
        cues.append(dict(type='spoken', start=float(seg.start), end=float(seg.end), en=text, zh='', words=words))
        print(f'{seg.start:.2f} - {seg.end:.2f}  {text}', file=sys.stderr)
    if not cues:
        raise RuntimeError('No valid speech segments were found.')
    return dict(format='grcn-transcript-v1', model='large-v3', device=device,
                compute_type=compute, language=info.language, duration=len(audio)/16000,
                vad=not args.no_vad, lowProbabilityThreshold=args.low_prob, cues=cues)


def annotation_turns(annotation):
    if hasattr(annotation, 'itertracks'):
        items = ((t, label) for t, _, label in annotation.itertracks(yield_label=True))
    else:
        items = iter(annotation)
    return sorted([(float(t.start), float(t.end), str(label)) for t, label in items if t.end > t.start])


def diarize(audio, args):
    import torch
    from pyannote.audio import Pipeline
    os.environ.setdefault('PYANNOTE_METRICS_ENABLED', '0')
    token = os.environ.get('HF_TOKEN')
    kwargs = {'token': token} if token else {}
    pipeline = Pipeline.from_pretrained(args.diarization_model, **kwargs)
    if pipeline is None:
        raise RuntimeError('Community-1 model access unavailable. Accept model terms and run hf auth login.')
    if not args.cpu and torch.cuda.is_available():
        pipeline.to(torch.device('cuda'))
    params = {'num_speakers': args.num_speakers} if args.num_speakers else {}
    waveform = torch.from_numpy(audio).float().unsqueeze(0)
    try:
        output = pipeline({'waveform': waveform, 'sample_rate': 16000}, **params)
    except RuntimeError:
        if args.cpu or not torch.cuda.is_available():
            raise
        print('Diarization GPU failed; retrying CPU.', file=sys.stderr)
        pipeline.to(torch.device('cpu'))
        output = pipeline({'waveform': waveform, 'sample_rate': 16000}, **params)
    exclusive = annotation_turns(output.exclusive_speaker_diarization)
    regular = annotation_turns(output.speaker_diarization)
    if not exclusive:
        raise RuntimeError('No speaker turns detected; use --no-diarization only if intentional.')
    labels = {}
    for _, _, label in exclusive:
        if label not in labels:
            labels[label] = f'Speaker {len(labels)+1}'
    return [(a,b,labels[label]) for a,b,label in exclusive], regular


def split_by_speaker(cues, turns):
    """Assign words by greatest temporal overlap; preserve ambiguous words as unknown."""
    out, warnings = [], []
    def assign(a,b):
        scores = {}
        for x,y,label in turns:
            if x >= b: break
            overlap = max(0., min(y,b)-max(x,a))
            if overlap: scores[label] = scores.get(label,0.) + overlap
        ranked = sorted(scores.items(), key=lambda x:x[1], reverse=True)
        if not ranked or ranked[0][1] < (b-a)*.5:
            return 'unknown'
        if len(ranked)>1 and ranked[0][1]-ranked[1][1] < (b-a)*.2:
            return 'unknown'
        return ranked[0][0]
    for cue in cues:
        words = cue.get('words') or []
        valid = all(math.isfinite(w['start']) and math.isfinite(w['end']) and w['end']>w['start'] for w in words)
        if not words or not valid:
            out.append(dict(cue,speaker='unknown'))
            warnings.append(f"{cue['start']:.2f}-{cue['end']:.2f}s: missing/invalid word timestamps; speaker unresolved")
            continue
        # Do not drop transcript text if the word list is incomplete.
        def normalized(t): return ''.join(t.split()).casefold()
        if normalized(''.join(w['text'] for w in words)) != normalized(cue['en']):
            out.append(dict(cue,speaker='unknown'))
            warnings.append(f"{cue['start']:.2f}-{cue['end']:.2f}s: word list differs from transcript; preserved original text")
            continue
        groups = []
        for word in words:
            who = assign(word['start'],word['end'])
            w = dict(word,speaker=who)
            if not groups or groups[-1][0] != who:
                groups.append((who,[]))
            groups[-1][1].append(w)
        for who, group in groups:
            a=min(w['start'] for w in group); b=max(w['end'] for w in group)
            # faster-whisper words normally include their leading spaces.
            text=''.join(w['text'] for w in group).strip()
            out.append(dict(type='spoken',speaker=who,start=a,end=b,en=text,zh='',words=group))
            if who=='unknown': warnings.append(f'{a:.2f}-{b:.2f}s: ambiguous speaker; verify manually')
    out.sort(key=lambda c:c['start'])
    for i in range(1,len(out)):
        prev, cur = out[i-1],out[i]
        if prev['end']>cur['start']:
            warnings.append(f"{cur['start']:.2f}s: overlapping ASR word boundaries; verify manually")
            if cur['start']>prev['start']:
                prev['end']=cur['start']
    return out,warnings


def overlap_warnings(turns):
    warnings=[]
    for i,(a,b,s) in enumerate(turns):
        for x,y,t in turns[i+1:]:
            if x>=b: break
            if s!=t and min(b,y)-max(a,x)>.15:
                warnings.append(f'{max(a,x):.2f}-{min(b,y):.2f}s: overlapping speech detected; check audio')
    return warnings


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--language',default='en')
    parser.add_argument('--cpu',action='store_true')
    parser.add_argument('--no-vad',action='store_true')
    parser.add_argument('--vad-threshold',type=float,default=.5)
    parser.add_argument('--low-prob',type=float,default=.5)
    parser.add_argument('--num-speakers',type=int,help='Known speaker count; omit for automatic detection.')
    parser.add_argument('--no-diarization',action='store_true',help='Explicitly disable speaker separation.')
    parser.add_argument('--diarization-model',default='pyannote/speaker-diarization-community-1',help='Community-1 model ID or downloaded local folder.')
    args=parser.parse_args()
    if not args.video.is_file(): parser.error('Input video does not exist.')
    if not 0<args.vad_threshold<1 or not 0<args.low_prob<1: parser.error('Thresholds must be between 0 and 1.')
    if args.num_speakers is not None and args.num_speakers<1: parser.error('Speaker count must be positive.')
    from faster_whisper.audio import decode_audio
    audio=decode_audio(str(args.video),sampling_rate=16000)
    turns,regular=[],[]
    if not args.no_diarization:
        print('Detecting speaker turns locally (Community-1)...',file=sys.stderr)
        turns,regular=diarize(audio,args)
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        except ImportError: pass
    import ctranslate2
    try: gpu=not args.cpu and ctranslate2.get_cuda_device_count()>0
    except Exception: gpu=False
    if gpu:
        try: result=transcribe(audio,args,'cuda')
        except Exception as exc:
            print(f'CUDA ASR failed; retrying CPU INT8: {exc}',file=sys.stderr)
            result=transcribe(audio,args,'cpu')
    else: result=transcribe(audio,args,'cpu')
    result['source']=args.video.name
    result['diarization']='disabled' if args.no_diarization else 'community-1'
    if turns:
        result['cues'], warnings=split_by_speaker(result['cues'],turns)
        result['warnings']=warnings+overlap_warnings(regular)
        result['speakerTurns']=[dict(start=a,end=b,speaker=s) for a,b,s in turns]
        result['speakerCount']=len(set(s for _,_,s in turns))
    else:
        for c in result['cues']: c['speaker']='unknown'
        result['warnings']=['Speaker diarization explicitly disabled.']
    output=args.out or args.video.with_suffix('.grcn-transcript.json')
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(f'Saved: {output}')


if __name__=='__main__':
    main()
