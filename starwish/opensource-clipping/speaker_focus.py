"""Local audio diarization and shot-local lip matching for portrait podcast clips."""

from contextlib import closing
from itertools import groupby
import math
from pathlib import Path
from statistics import median, pstdev

from dynamic_split import layout_at
from framing import rgb_frames


MODEL_DIR = Path("/opt/osc-framing")
SAMPLE_RATE = 16000
STEP = 0.08  # Sortformer subsamples eight 10 ms mel frames.
FPS = 30
STRIDE = 2


def speaker_scores(pcm, model_dir):
    """Run the exported Sortformer frontend and acoustic model on CPU."""
    import numpy as np
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2

    def session(name):
        return ort.InferenceSession(str(model_dir / name), options, providers=["CPUExecutionProvider"])

    samples = np.frombuffer(pcm, dtype="<f4")
    if not len(samples) or np.max(np.abs(samples)) < 1e-5:
        return
    mel, step = session("mel.onnx"), session("step.onnx")
    # Keep one frame of left context, forty frames of lookahead and a bounded
    # history of preceding embeddings. Never feed lookahead into history twice.
    # Short clips fit in one pass, so no speaker context is lost to eviction.
    chunk, right = 750 if len(samples) <= 60 * SAMPLE_RATE else 340, 40
    history = np.empty((1, 0, 512), dtype=np.float32)
    hop = round(STEP * SAMPLE_RATE)
    for offset in range(0, len(samples), chunk * hop):
        start = max(0, offset - hop)
        block = samples[start:offset + (chunk + right) * hop]
        if len(block) < hop:
            block = np.pad(block, (0, hop - len(block)))
        features, lengths = mel.run(None, {"audio": block[None, :]})
        scores, embeddings, _ = step.run(None, {
            "chunk": features.transpose(0, 2, 1), "chunk_lengths": lengths,
            "spkcache": history[:, :-40], "fifo": history[:, -40:],
        })
        left = int(offset > 0)
        first = history.shape[1] + left
        yield from scores[0, first:first + chunk]
        new = embeddings[:, left:left + chunk]
        # Sortformer orders speakers by first appearance. Keep early exemplars
        # as well as recent context so the speaker slots do not rotate each step.
        history = np.concatenate((history, new), axis=1)
        if history.shape[1] > 380:
            history = np.concatenate((history[:, :188], history[:, -192:]), axis=1)


def voice_turns(scores, length):
    """Keep concurrent speakers. Bridge brief probability dips within a voice."""
    spans = {}
    for i, row in enumerate(scores):
        for speaker, probability in enumerate(row):
            if probability < 0.65 or not math.isfinite(probability):
                continue
            runs = spans.setdefault(speaker, [])
            if not runs or i - runs[-1][1] > 2:
                runs.append([i, i + 1])
            else:
                runs[-1][1] = i + 1
    turns = [{"speaker": f"SPEAKER_{speaker:02d}", "start": round(a * STEP, 4),
              "end": min(length, round(b * STEP, 4))}
             for speaker, runs in spans.items() for a, b in runs
             if b - a >= 3 and a * STEP < length]
    return sorted(turns, key=lambda t: t["start"])


def solo_windows(layouts, turns, length):
    """Split at edits and voice boundaries, never carry a side across shots."""
    # Sweep the audio events once. Half-open intervals prevent an overlap
    # when one person starts on the same frame that another stops.
    events = {}
    for turn in turns:
        for key, add in (("start", True), ("end", False)):
            frame = math.ceil(turn[key] * FPS - 1e-7)
            events.setdefault(frame, []).append((add, turn["speaker"]))
    active = set()
    layout = iter(layouts)
    current = next(layout)
    following = next(layout, None)
    shot = 0
    for frame in range(math.ceil(length * FPS - 1e-7)):
        while following and frame >= round(following.time * FPS):
            if following.cut or following.split != current.split:
                shot += 1
            current, following = following, next(layout, None)
        for add, speaker in events.get(frame, ()):
            if add:
                active.add(speaker)
            else:
                active.discard(speaker)
        speaker = next(iter(active)) if current.split and len(active) == 1 else None
        yield shot, speaker


def candidate_spans(layouts, turns, length):
    cuts = {round(p.time * FPS) for p in layouts if p.cut}
    start = 0
    for (_, speaker), group in groupby(solo_windows(layouts, turns, length)):
        stop = start + sum(1 for _ in group)
        if speaker and stop - start >= 12:  # skip interjections shorter than 400 ms
            # A one-frame neutral layout just before a cut looks like a flash.
            # Only extend into silence, never over another voice.
            if stop + 1 in cuts and not any(t["start"] <= stop / FPS < t["end"] for t in turns):
                stop_at = stop + 1
            else:
                stop_at = stop
            yield start, stop_at, speaker
        start = stop


def mouth_opening(rgb, center, detector, mp):
    """Normalized inner lip separation, independent of crop scale and head roll."""
    h, w = rgb.shape[:2]
    radius = round(min(h, w) * 0.16)
    x, y = round(center[0] * w), round(center[1] * h)
    if radius < 12:
        return None
    crop = rgb[max(0, y-radius):y+radius, max(0, x-radius):x+radius].copy()
    faces = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)).face_landmarks
    if not faces:
        return None
    face = faces[0]

    def distance(i, j):
        a, b = face[i], face[j]
        return math.hypot(a.x - b.x, a.y - b.y, a.z - b.z)

    width = distance(61, 291)
    if width < 0.04:
        return None
    return distance(13, 14) / width


def lip_score(values):
    valid = [v for v in values if v is not None]
    # An open but stationary mouth (e.g. a smile) is weak evidence. Require
    # sustained articulation and ignore jumps over a missing landmark.
    delta = [abs(b - a) for a, b in zip(values, values[1:]) if a is not None and b is not None]
    if len(valid) < max(5, len(values) * 0.45) or len(delta) < 3:
        return 0.0
    return pstdev(valid) + median(delta)


def match_side(left, right):
    a, b = lip_score(left), lip_score(right)
    if max(a, b) < 0.07 or min(a, b) >= 0.07 or max(a, b) < 1.65 * min(a, b):
        return None
    return "left" if a > b else "right"


def match_faces(frames, layouts, spans, detector, mp):
    """Score both panels independently for each uninterrupted single-voice span."""
    frames = enumerate(frames)
    for start, stop, speaker in spans:
        left, right = [], []
        for i, rgb in frames:
            frame = i * STRIDE
            if frame < start:
                continue
            point = layout_at(layouts, frame / FPS)
            left.append(mouth_opening(rgb, point.top, detector, mp))
            right.append(mouth_opening(rgb, point.bottom, detector, mp))
            if frame + STRIDE >= stop:
                break
        side = match_side(left, right)
        if side:
            yield {"start": start / FPS, "end": stop / FPS, "speaker": speaker, "side": side}


def analyze_speakers(source, seek, start, length, index, layouts, ffmpeg, input_options, run_media,
                     *, model_dir=MODEL_DIR):
    """Analyze original dialogue before any music, cuts, teaser or B-roll."""
    import mediapipe as mp

    pcm = run_media([*ffmpeg, "-ss", f"{seek:.6f}", "-t", f"{length:.6f}", *input_options,
                     "-i", str(source), "-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE),
                     "-f", "f32le", "pipe:1"], "Speaker audio extraction")
    voices = voice_turns(speaker_scores(pcm, model_dir), length) if pcm else []
    spans = list(candidate_spans(layouts, voices, length))
    matches = []
    if spans:
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_dir / "face_landmarker.task")),
            min_face_detection_confidence=0.35, min_face_presence_confidence=0.4)
        frames = rgb_frames(source, seek, length, index, ffmpeg, input_options, FPS, size=960, stride=STRIDE)
        with closing(frames), mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
            matches = list(match_faces(frames, layouts, spans, detector, mp))

    def absolute(turn):
        return {**turn, "start": round(start + turn["start"], 9),
                "end": round(start + min(length, turn["end"]), 9)}

    return [absolute(turn) for turn in matches], {
        "model": "nvidia/diar_streaming_sortformer_4spk-v2.1", "timebase": "absolute_source_seconds",
        "turns": [absolute(turn) for turn in voices], "matched_intervals": len(matches),
        "ambiguous_intervals": len(spans) - len(matches),
    }
