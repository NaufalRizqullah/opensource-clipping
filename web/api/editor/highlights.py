"""Local speech recognition and selection of distinct, sentence-aligned clips."""
import bisect
import os
from functools import lru_cache
from itertools import groupby
from pathlib import Path

from . import render
from .captions import parse_srt


@lru_cache(maxsize=1)
def speech_model():
    from faster_whisper import WhisperModel
    return WhisperModel(os.environ["OSC_WHISPER_DIR"], device="cpu", compute_type="int8",
                        cpu_threads=3, local_files_only=True)


def transcribe(source, meta, work, options, report):
    duration = meta["duration"]
    if options.srt.strip():
        words = parse_srt(options.srt, 0, duration)
        if not words:
            raise ValueError("Tidak ada subtitle SRT dalam durasi sumber.")
        return [{"words": [dict(word=w.text, start=w.start/1000, end=w.end/1000, estimated=True)
                           for w in group]} for _,group in groupby(words,key=lambda w:w.group)], "srt"
    if not meta["audio"]:
        return [], "silent"
    # Give the recognizer a local PCM stream, never an untrusted URL or playlist.
    # WAV has no timestamps. Preserve leading silence and gaps in decoded audio
    # so Whisper word times refer to the same clock as source cuts and exports.
    path = work / "voice.wav"
    render.execute([*render.INPUT, "-i", str(source), "-vn", "-map", "0:a:0", "-ac", "1",
                    "-af", "aresample=16000:async=1:first_pts=0",
                    "-t", str(duration/1000), str(path)], work, duration,
                   lambda p: report(p//10))
    segments, info = speech_model().transcribe(
        str(path), language=options.language or None, word_timestamps=True, beam_size=3,
        vad_filter=True, condition_on_previous_text=False)
    result = []
    for seg in segments:
        report(min(99, 10+int(90000*seg.end/duration)))
        words = [dict(word=w.word.strip()[:160], start=w.start, end=min(duration/1000, w.end))
                 for w in seg.words or [] if w.word.strip() and w.end > w.start]
        if words:
            result.append(dict(language=info.language, words=words))
    return result, "whisper"


@lru_cache(maxsize=1)
def encoder():
    import onnxruntime as ort
    from tokenizers import Tokenizer
    folder = Path(os.environ["OSC_RANKER_DIR"])
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=128)
    tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(folder / "model_quint8_avx2.onnx"), opts,
                                   providers=["CPUExecutionProvider"])
    return tokenizer, session


def embeddings(texts, report):
    import numpy as np
    tokenizer, session = encoder()
    result = []
    for first in range(0, len(texts), 12):
        report(int(100*first/len(texts)))
        tokens = tokenizer.encode_batch(texts[first:first+12])
        inputs = dict(input_ids=np.array([t.ids for t in tokens], dtype=np.int64),
                      attention_mask=np.array([t.attention_mask for t in tokens], dtype=np.int64),
                      token_type_ids=np.array([t.type_ids for t in tokens], dtype=np.int64))
        hidden = session.run(None, {k.name: inputs[k.name] for k in session.get_inputs()})[0]
        pooled = (hidden * inputs["attention_mask"][:, :, None]).sum(axis=1)
        result.extend(pooled/np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-6))
    return np.array(result)


def select(words, duration, count, seconds, topic, report):
    """Build candidates around natural pauses. Reserve disjoint time for each result."""
    span = min(seconds*1000, duration)
    count = min(count, max(1, duration//3000))
    span = min(span, duration//count)
    edges = [0]
    for left, right in zip(words, words[1:]):
        gap = right["start"]-left["end"]
        if gap >= 350 or left["text"].endswith((".", "?", "!", "。")):
            edges.append((left["end"]+right["start"])//2)
    edges.append(duration)
    starts = [w["start"] for w in words]
    ends = [w["end"] for w in words]

    def snap(t):
        i = bisect.bisect_left(edges, t)
        near = min(edges[max(0,i-1):i+1], key=lambda m: abs(t-m))
        if abs(t-near) < min(2200, span*.17):
            return near
        i = bisect.bisect_left(starts, t)
        if i and ends[i-1] > t:
            return min([starts[i-1], ends[i-1]], key=lambda m:abs(t-m))
        return t

    # Limit encoder work even for long interviews. Always include the full grid
    # for short sources. Snapping the same boundary twice preserves adjacency.
    step = max(span//2, duration//400, 1)
    slots = set(range(0, duration-span+1, step)) | {duration-span}
    slots.update(i*span for i in range(count))
    ranges = sorted({(snap(t),snap(t+span)) for t in slots if snap(t+span)-snap(t) >= span*.55})
    candidates = []
    for a,b in ranges:
        segment = words[bisect.bisect_left(starts,a):bisect.bisect_left(starts,b)]
        text = " ".join(w["text"] for w in segment)
        if text:
            candidates.append((a,b,text))
    if not candidates:
        # A silent video can still be recut and captioned manually.
        return [(i*duration//count, i*duration//count+span, "") for i in range(count)]
    import numpy as np
    prompts = [topic or "An important insight, surprising story, question or practical advice.",
               "Penjelasan menarik, pengalaman mengejutkan, solusi atau pelajaran penting."]
    vectors = embeddings(prompts+[x[2] for x in candidates], report)
    content = vectors[2:]
    target = vectors[0] if topic else (vectors[0]+vectors[1]+content.mean(axis=0))/3
    score = content @ target
    for i,(a,b,text) in enumerate(candidates):
        score[i] += .06*min(1, len(text)*100/(b-a)) + .025*(a in edges) + .025*(b in edges)
    results, available = [], list(range(len(candidates)))
    while available and len(results) < count:
        # Avoid picking a central window that would crowd out both neighbours.
        def capacity(i):
            a,b,_ = candidates[i]
            cursor, total = 0, 1
            for j in available:
                x,y,_ = candidates[j]
                if x >= cursor and (y <= a or x >= b):
                    cursor, total = y, total+1
            return total
        ranked = sorted(available, key=lambda i:score[i], reverse=True)
        best = next((i for i in ranked if capacity(i) >= count-len(results)), ranked[0])
        a,b,text = candidates[best]
        results.append((a,b,text))
        score -= .18*np.maximum(0, content @ content[best])
        available = [i for i in available if candidates[i][1]<=a or candidates[i][0]>=b]
    return results
