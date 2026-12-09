import sys, json
from faster_whisper import WhisperModel
model_name, lang = sys.argv[1], sys.argv[2]
m = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=4)
for p in sys.argv[3:]:
    import numpy as np, wave; wf=wave.open(p); a=np.frombuffer(wf.readframes(wf.getnframes()),np.int16).astype(np.float32)/32768
    segs, info = m.transcribe(a, language=None if lang=='auto' else lang, word_timestamps=True, initial_prompt="Қайырлы күн, достар! Sanroom сантехника дүкенінде үлкен ұтыс ойыны басталды. 6-шы желтоқсаннан 25-ші желтоқсанға дейін. Қатысу шарттары өте оңай. Instagram және TikTok аккаунтымызға тіркелу. Газ плита, вытяжка, Ariston су жылытқыштары, бағалы сыйлықтар. Жаңа жылды Sanroom дүкенінің сыйлықтарымен қарсы алыңыз.", vad_filter=False, beam_size=5)
    out = []
    for s in segs:
        out.append(dict(start=s.start, end=s.end, text=s.text, words=[dict(w=w.word, s=w.start, e=w.end, p=w.probability) for w in s.words]))
    print("==", p, info.language, round(info.language_probability,2))
    for s in out: print(f"{s['start']:6.2f}-{s['end']:6.2f} {s['text']}")
    json.dump(out, open(p.rsplit('.',1)[0] + f'.{model_name.split("/")[-1]}.json', 'w'), ensure_ascii=False, indent=1)
