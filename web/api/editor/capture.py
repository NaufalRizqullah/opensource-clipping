"""Optional sink installed exclusively on generated dashboard jobs."""
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path

from clipping import trim_core
from . import library, render, store
from .captions import Draft, Style, Word, compile_ass

log = logging.getLogger(__name__)


def ms(seconds):
    return round(float(seconds) * 1000)


def transcript(segments, estimated=False):
    """Normalize once. Never mutate the engine's segments or keep provider payloads."""
    words = []
    for index, segment in enumerate(segments or []):
        tokens = segment.get("words") or []
        if not tokens and segment.get("text"):
            pieces = segment["text"].split()
            start, stop = float(segment["start"]), float(segment["end"])
            step = (stop-start)/max(1, len(pieces))
            tokens = [dict(word=text, start=start+i*step, end=start+(i+1)*step, estimated=True)
                      for i, text in enumerate(pieces)]
        for num, token in enumerate(tokens):
            text = str(token.get("word", token.get("text", ""))).strip()
            start, stop = max(0, ms(token["start"])), ms(token["end"])
            if text and stop > start:
                words.append(dict(id=f"s{index}w{num}", group=f"s{index}", text=text, start=start,
                                  end=stop, estimated=estimated or bool(token.get("estimated"))))
    return sorted(words, key=lambda w: w["start"])


def timeline(parts, durations, *, main, hook, voice, bounds, spans, hook_bounds, hook_spans, custom_hook):
    """Use actual concat order and measured TS lengths between independent inputs."""
    result = []

    def add(kind, start, stop, offset, length, caption=False):
        result.append(dict(id=f"p{len(result)}", kind=kind, start=start, end=stop, offset=offset,
                           duration=length, caption=caption))

    cursor = 0
    for path, duration in zip(parts, durations):
        if path == main and spans:
            segments = trim_core.source_segments(*bounds, spans)
            frames = 0
            for segment, (first, stop) in zip(segments, spans):
                offset = ms(frames / trim_core.FPS)
                frames += stop-first
                add("main", ms(segment["start_time"]), ms(segment["end_time"]), cursor+offset,
                    ms(frames/trim_core.FPS)-offset, True)
        elif path == main:
            add("main", *map(ms, bounds), cursor, duration, True)
        elif path == voice:
            add("voiceover", 0, duration, cursor, duration, True)
        elif path == hook and hook_spans:
            for span in hook_spans:
                add("hook_v2", ms(span.start), ms(span.content_end), cursor+ms(span.offset), ms(span.duration))
                if span.flash_frames:
                    add("flash", 0, ms(span.flash_frames/trim_core.FPS),
                        cursor+ms(span.flash_start/trim_core.FPS), ms(span.flash_frames/trim_core.FPS))
        elif path == hook:
            add("hook", *map(ms, hook_bounds), cursor, duration, not custom_hook)
        else:
            add("glitch", 0, duration, cursor, duration)
        cursor += duration
    return result


def project(parts, duration, source, voice):
    result = []
    last = 0
    for part in parts:
        if not part["caption"]:
            continue
        for word in voice if part["kind"] == "voiceover" else source:
            if word["start"] >= part["end"]:
                break
            if word["end"] <= part["start"]:
                continue
            offset = part["offset"] - part["start"]
            start = max(last, part["offset"], word["start"]+offset)
            end = min(duration, part["offset"]+part["duration"], min(word["end"],part["end"])+offset)
            if end > start:
                result.append(Word(id=part["id"]+"_"+word["id"], group=part["id"]+"_"+word["group"],
                                   text=word["text"], start=start, end=end, estimated=word["estimated"]))
                last = end
    return result


class Capture:
    def __init__(self, job):
        self.job = job
        self.generation = store.uid()
        self.folder = store.root() / "sources" / self.generation
        self.ids = {}
        self.pending = {}
        self.ready = False

    def source(self, path, segments, origin):
        try:
            self.folder.mkdir()
            source = Path(path)
            render.require_space(self.folder, source.stat().st_size)
            self.words = transcript(segments, estimated=origin == "json3")
            target = self.folder / "source.media"
            shutil.copyfile(source, target)
            self.source_hash = render.fingerprint(target)
            self.media = render.probe(target)
            data = dict(origin=origin, words=self.words, fingerprint=self.source_hash,
                        language=next((s["language"] for s in segments if s.get("language")), None))
            (self.folder / "words.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            self.ready = True
        except Exception as exc:
            log.warning("Running original pipeline without editor capture (%s)", type(exc).__name__)

    def finalize(self, cfg, manifest, output, parts, *, voice_segments, overlays, bgm, speakers, split,
                 voice_file=None, report=lambda _: None, **timing):
        dest = Path(output)
        rank = manifest["rank"]
        clip_id = store.uid()
        folder = store.clip_dir(clip_id)
        folder.mkdir()
        self.pending[rank] = clip_id
        master = folder / "master.mp4"
        original = folder / "original.mp4"
        render.require_space(folder, dest.stat().st_size * 3)
        shutil.copyfile(dest, master)
        info = render.probe(master)
        render.verify(master, info["duration"])
        durations = [render.probe(path)["duration"] for path in parts]
        program = timeline(parts, durations, **timing)
        info.update(parts=program, source_hash=self.source_hash, source_media=self.media, split=bool(split),
                    seam=round((manifest.get("effective_top_ratio") or 0)*info["height"]),
                    advanced=cfg.use_advanced_text, hook_advanced=cfg.use_advanced_text_on_hook,
                    typography=manifest.get("typography_plan") or [],
                    custom_hook=bool(timing["custom_hook"]),
                    camera_switch=bool(not split and manifest.get("ratio") != "16:9"
                                       and getattr(cfg, "use_camera_switch", False)
                                       and len({s.get("speaker") for s in speakers or []}) >= 2),
                    layout=dict(ratio=manifest.get("ratio"), layout=manifest.get("layout", "standard"),
                                render_height=str(getattr(cfg, "render_output_height", "1080")),
                                facecam_roi=manifest.get("facecam_roi"),
                                requested_roi=getattr(cfg, "facecam_roi", "auto"),
                                game_crop=manifest.get("game_crop", "1:1"),
                                top_ratio=manifest.get("top_ratio", .35),
                                auto_facecam_height=manifest.get("auto_facecam_height", False),
                                effective_top_ratio=manifest.get("effective_top_ratio")),
                    speakers=[{k:s[k] for k in ("start","end","speaker") if k in s} for s in (speakers or [])],
                    bgm=render.fingerprint(Path(bgm)) if bgm else None, overlays=[])
        # Persist the chosen song, narration and used footage before scratch cleanup.
        # The verified generation source is the pre-mix speech stem.
        def retain(file, kind):
            if file:
                try:
                    return library.capture(clip_id,file,kind)["id"]
                except (OSError, ValueError):
                    log.warning("Editor stem unavailable, retaining original mix")
            return None

        info.update(song_asset=retain(bgm,"audio"),voice_asset=retain(voice_file,"audio"),
                    music_mode=getattr(cfg,"bgm_mode","ducking"),
                    music_volume=round(100*getattr(cfg,"bgm_base_volume",.25)))
        seen = set()
        for item in overlays:
            file = Path(item.get("filepath", ""))
            start, end = item["start_time"], item["end_time"]
            key = (file,start,end)
            if key in seen or not any(p["kind"]=="main" and p["start"]<ms(end) and p["end"]>ms(start)
                                      for p in program):
                continue
            seen.add(key)
            info["overlays"].append(dict(asset=retain(file,"video"), start=start, end=end,
                                         hash=render.fingerprint(file) if file.is_file() else None))
        style = Style(preset=cfg.gaya_font_aktif, enabled=not cfg.no_subs, karaoke=cfg.use_karaoke_effect,
                      words_per_group=cfg.max_kata_per_subtitle)
        draft = Draft(style=style, words=project(program, info["duration"], self.words, transcript(voice_segments)))
        ass = compile_ass(draft, info)
        (folder / "captions.ass").write_text(ass, encoding="utf-8")
        if "Dialogue:" in ass:
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                rendered = Path(tmp) / "initial.mp4"
                render.render(master, rendered, ass, info, report)
                shutil.copyfile(rendered, original)
                os.replace(rendered, dest)
        else:
            os.link(master, original)
        self.pending[rank] = (clip_id, info, draft)

    def publish(self, row):
        rank = row["rank"]
        item = self.pending.get(rank)
        if row.get("status") == "success" and isinstance(item, tuple):
            clip_id, info, draft = item
            try:
                store.publish(clip_id, self.job, self.generation, rank, info, draft)
            except Exception as exc:
                log.warning("Could not index editor media (%s)", type(exc).__name__)
            else:
                self.ids[rank] = clip_id
                del self.pending[rank]
                return {**row, "editor_id": clip_id}
        return row

    def finish(self):
        for item in self.pending.values():
            shutil.rmtree(store.clip_dir(item[0] if isinstance(item, tuple) else item), ignore_errors=True)
        if not self.ids:
            shutil.rmtree(self.folder, ignore_errors=True)
