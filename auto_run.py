#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import json
import shlex
import argparse
import subprocess
from pathlib import Path
from typing import List, Dict, Any
from tqdm import tqdm
import warnings
import torch
import hashlib
import pickle
import shutil

warnings.filterwarnings("ignore", message=".*pkg_resources is deprecated.*")
warnings.filterwarnings("ignore", message=".*list_audio_backends has been deprecated.*")
warnings.filterwarnings("ignore", message=".*pyannote.audio 0.0.1.*")
warnings.filterwarnings("ignore", message=".*torch 1.10.*")

import whisperx
from whisperx.diarize import DiarizationPipeline, assign_word_speakers

try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=Path(__file__).with_name(".env"), override=False)
except Exception:
    pass

# ---------- Utils ----------

def run(cmd: str):
    print(f"→ {cmd}")
    proc = subprocess.run(shlex.split(cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        raise RuntimeError(f"Befehl fehlgeschlagen (Exit {proc.returncode})")
    if proc.stdout:
        print(proc.stdout)

def ffprobe_duration_seconds(path: Path) -> float:
    cmd = f'ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "{path}"'
    proc = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"ffprobe konnte Dauer nicht ermitteln: {path}\n{proc.stderr}")
    return float(proc.stdout.strip())

def ensure_ffmpeg():
    try:
        subprocess.run(["ffmpeg", "-hide_banner", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        subprocess.run(["ffprobe", "-hide_banner", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    except Exception:
        print("ffmpeg/ffprobe nicht gefunden. Bitte ffmpeg installieren und in den PATH aufnehmen.")
        sys.exit(1)

def format_ts(seconds: float) -> str:
    if seconds is None:
        return "??:??:??"
    s = max(0, int(round(seconds)))
    h, r = divmod(s, 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def split_to_wav_chunks(src: Path, out_dir: Path, minutes: int) -> List[Path]:
    """Re-encode in 16k mono WAV und in N-Minuten-Chunks splitten."""
    out_dir.mkdir(parents=True, exist_ok=True)
    seg_s = minutes * 60
    pattern = str(out_dir / "part_%03d.wav")
    # direkt beim Split re-encoden
    cmd = (
        f'ffmpeg -hide_banner -y -i "{src}" '
        f'-f segment -segment_time {seg_s} -reset_timestamps 1 '
        f'-ac 1 -ar 16000 -c:a pcm_s16le "{pattern}"'
    )
    run(cmd)
    files = sorted(out_dir.glob("part_*.wav"))
    return files

def make_full_wav(src: Path, out_wav: Path):
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if out_wav.exists():
        return
    cmd = f'ffmpeg -hide_banner -y -i "{src}" -ac 1 -ar 16000 -c:a pcm_s16le "{out_wav}"'
    run(cmd)

def shift_alignment(aligned: Dict[str, Any], offset: float) -> Dict[str, Any]:
    """Zeiten im Alignment um offset (Sekunden) nach vorne schieben."""
    out = {"segments": []}
    for seg in aligned.get("segments", []):
        new_seg = dict(seg)
        if "start" in new_seg: new_seg["start"] = (new_seg["start"] or 0.0) + offset
        if "end"   in new_seg: new_seg["end"]   = (new_seg["end"]   or 0.0) + offset
        if "words" in new_seg and isinstance(new_seg["words"], list):
            new_words = []
            for w in new_seg["words"]:
                w2 = dict(w)
                if "start" in w2 and w2["start"] is not None: w2["start"] += offset
                if "end"   in w2 and w2["end"]   is not None: w2["end"]   += offset
                new_words.append(w2)
            new_seg["words"] = new_words
        out["segments"].append(new_seg)
    return out

def write_markdown(segments: List[Dict[str, Any]], md_path: Path):
    """Markdown: pro Segment eine Zeile mit Zeit & Sprecher."""
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Transkript (kontinuierlich)\n\n")
        for seg in segments:
            speaker = seg.get("speaker", "SPEAKER_??")
            start = format_ts(seg.get("start"))
            text = seg.get("text", "").strip().replace("\n", " ")
            f.write(f"- [{start}] **{speaker}**: {text}\n")

def write_json(obj: Any, json_path: Path):
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)

# ---------- Minimal-Cache (Dateiname + Hash) ----------
def clean_work_dir(work: Path):
    cache_root = work / "cache"
    if cache_root.exists():
        shutil.rmtree(cache_root, ignore_errors=True)
        print(f"Workdir gelöscht: {cache_root}")

def sha256_hex(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def chunk_cache_dir(work: Path, wav_path: Path) -> Path:
    h = sha256_hex(wav_path)[:12]
    cdir = work / "cache" / f"{wav_path.stem}_{h}"
    cdir.mkdir(parents=True, exist_ok=True)
    return cdir

def global_dia_cache_dir(work: Path, full_wav: Path) -> Path:
    h = sha256_hex(full_wav)[:12]
    cdir = work / "cache" / f"global_diar_{h}"
    cdir.mkdir(parents=True, exist_ok=True)
    return cdir

def load_json_if(p: Path):
    return json.load(open(p, "r", encoding="utf-8")) if p.exists() else None

def save_json_to(p: Path, obj: Any):
    json.dump(obj, open(p, "w", encoding="utf-8"), ensure_ascii=False)

def load_pkl_if(p: Path):
    return pickle.load(open(p, "rb")) if p.exists() else None

def save_pkl_to(p: Path, obj: Any):
    pickle.dump(obj, open(p, "wb"))

# ---------- Recap-Outputs ----------

def write_recap_template(md_path: Path):
    md = """# DnD-Recap (Vorlage)

## Kurz-Zusammenfassung (max. 8 Sätze)

## Wichtige Plotpunkte
- 

## NPCs (Name – Rolle – Status)
- 

## Orte (Name – Bedeutung)
- 

## Quests & Ziele
### Offen
- 
### Abgeschlossen
- 

## Loot / Items (wer hat was?)
- 

## Offene Fragen / Hinweise
- 

## To-Dos für nächste Sitzung
- 
"""
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)

def write_recap_prompt(prompt_path: Path, transcript_json_path: Path):
    prompt = f"""Erzeuge einen präzisen, deutschsprachigen Recap einer DnD-Sitzung basierend auf der JSON-Transkription:
Pfad: {transcript_json_path}

ANFORDERUNGEN:
- Schreibe im Präteritum, sachlich und knapp (max. ~400–700 Wörter).
- Nenne wichtige Charaktere (Spieler & NPCs) beim ersten Auftreten kurz mit Rolle.
- Struktur: Kurz-Zusammenfassung, Plotpunkte, NPCs (Name – Rolle – Status), Orte (Name – Bedeutung), Quests (offen/abgeschlossen), Loot/Items, Offene Fragen, To-Dos für nächste Sitzung.
- Keine Spekulationen. Nutze nur Inhalte aus dem Transkript.
- Fasse Rollenspiel-Gespräche zusammen, vermeide „Füllwörter“.

Gib die Antwort als Markdown mit Überschriften (###) je Abschnitt aus.
"""
    with open(prompt_path, "w", encoding="utf-8") as f:
        f.write(prompt)

# ---------- Hauptablauf ----------

def main():
    parser = argparse.ArgumentParser(description="Auto-Split → ASR/Align je Chunk → globale Diarisierung → zusammenführen.")
    parser.add_argument("audio", type=Path, help="Eingabedatei (z. B. audio.mp3)")
    parser.add_argument("--minutes", type=int, default=5, help="Chunk-Länge in Minuten (default: 5)")
    parser.add_argument("--work", type=Path, default=Path("workdir"), help="Arbeitsverzeichnis (default: ./workdir)")
    parser.add_argument("--model", type=str, default="large-v2", help="WhisperX-Modell (z. B. large-v3, large-v2, medium)")
    parser.add_argument("--compute-type", type=str, default="auto", help="CTranslate2 compute_type (cpu: int8|int8_float16|int16|float32)")
    parser.add_argument("--language", type=str, default="de", help="Sprachcode (ASR & Alignment)")
    parser.add_argument("--batch-size", type=int, default=16, help="Batchgröße für Transkription")
    parser.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda")
    parser.add_argument("--hf-token", type=str, default="", help="HF-Token (wenn nicht via env)")
    parser.add_argument("--hf-token-env", type=str, default="HF_TOKEN", help="Name der Env-Var für HF-Token")
    parser.add_argument("--clean", action="store_true", help="Caches unter workdir/cache vor dem Lauf löschen")
    parser.add_argument('--greedy', action='store_true')
    parser.add_argument('--no-greedy', dest='greedy', action='store_false')
    parser.set_defaults(greedy=True)
    args = parser.parse_args()

    ensure_ffmpeg()

    # Token
    hf_token = args.hf_token or os.getenv(args.hf_token_env)
    if not hf_token:
        print(f"Fehlendes HF-Token: Bitte Env-Var {args.hf_token_env} setzen (Zugriff auf pyannote-Modelle).")
        sys.exit(1)

    work = args.work
    chunks_dir = work / "chunks"
    full_wav = work / "full.wav"
    out_md = work / "transcript.md"
    out_json = work / "transcript.json"
    recap_tmpl = work / "recap_template.md"
    recap_prompt = work / "recap_prompt_de.txt"

    cache_root = work / "cache"

    if args.clean and work.exists():
        shutil.rmtree(cache_root, ignore_errors=True)
        print(f"Workdir gelöscht: {cache_root}")

    work.mkdir(parents=True, exist_ok=True)


    compute_type = args.compute_type
    device = args.device
    batch_size = args.batch_size

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using Device: {device}")
    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"

    # 1) Vorbereitung: WAV für globale Diarisierung + 5-Minuten-Chunks (WAV)
    print("==> Re-encode gesamte Datei (mono, 16 kHz) für globale Diarisierung ...")
    make_full_wav(args.audio, full_wav)

    print(f"==> Splitte in {args.minutes}-Minuten-Chunks …")
    chunk_files = split_to_wav_chunks(args.audio, chunks_dir, args.minutes)
    if not chunk_files:
        print("Keine Chunks erzeugt.")
        sys.exit(1)

    # 2) Modelle laden (einmal)
    print("==> Lade Modelle ...")
    asr_opts = {"beam_size": 1} if (device == "cpu" and args.greedy) else {}

     # optional: "patience": 1, "best_of": 1, "no_speech_threshold": 0.6, ...

    model = whisperx.load_model(args.model, device, compute_type=compute_type, language=args.language, asr_options=asr_opts)
    model_a, metadata = whisperx.load_align_model(language_code=args.language, device=device)
    diar = DiarizationPipeline("pyannote/speaker-diarization-3.1", use_auth_token=hf_token, device=device)

    # 3) Globale Diarisierung (einmal, mit Cache)
    print("==> Starte globale Diarisierung (gesamte Datei) …")
    gcache = global_dia_cache_dir(work, full_wav)
    dia_pkl = gcache / "dia.pkl"
    if dia_pkl.exists():
        dia_segments = load_pkl_if(dia_pkl)
        print(f"   ↳ globaler Diar-Cache genutzt: {dia_pkl.name}")
    else:
        dia_segments = diar(str(full_wav))
        save_pkl_to(dia_pkl, dia_segments)
        print(f"   ↳ globaler Diar-Cache geschrieben: {dia_pkl.name}")

    # 4) Pro Chunk: ASR + Alignment + Offset + Speaker-Zuordnung
    all_segments: List[Dict[str, Any]] = []
    seg_seconds = args.minutes * 60
    total_audio = ffprobe_duration_seconds(full_wav)

    pbar = tqdm(total=len(chunk_files), desc="Chunks", ncols=100)
    for idx, wav in enumerate(chunk_files):
        chunk_offset = idx * seg_seconds
        cdir = chunk_cache_dir(work, wav)
        asr_json = cdir / "asr.json"
        aln_json = cdir / "align.json"
        mrg_json = cdir / "merged.json"

        # ASR (Cache)
        asr_res = load_json_if(asr_json)
        if asr_res is None:
            audio = whisperx.load_audio(str(wav))
            asr_res = model.transcribe(audio, batch_size=batch_size, language=args.language)
            save_json_to(asr_json, asr_res)
        else:
            audio = whisperx.load_audio(str(wav))  # wird fürs Alignment gebraucht

        # Alignment (Cache)
        aligned = load_json_if(aln_json)
        if aligned is None:
            aligned = whisperx.align(asr_res["segments"], model_a, metadata, audio, device)
            save_json_to(aln_json, aligned)

        # Zeiten global verschieben
        aligned_shifted = shift_alignment(aligned, chunk_offset)

        # Merge (Cache) – hängt von globaler Diar + shifted alignment ab
        merged = load_json_if(mrg_json)
        if merged is None:
            merged = assign_word_speakers(dia_segments, aligned_shifted)
            save_json_to(mrg_json, merged)

        # Segmente einsammeln
        for seg in merged.get("segments", []):
            spk = seg.get("speaker", None) or "SPEAKER_??"
            all_segments.append({
                "start": seg.get("start"),
                "end": seg.get("end"),
                "speaker": spk,
                "text": seg.get("text", "").strip(),
                "words": seg.get("words", []),
            })

        pbar.set_postfix_str(f"Chunk {idx+1}/{len(chunk_files)} @ +{format_ts(chunk_offset)} [cache: {cdir.name}]")
        pbar.update(1)

    pbar.close()

    # 5) Sortieren & Ausgeben
    all_segments.sort(key=lambda s: (s["start"] if s["start"] is not None else 0.0))
    print(f"==> Schreibe Ergebnisse...")
    write_markdown(all_segments, out_md)
    write_json({"segments": all_segments, "audio_seconds": total_audio}, out_json)
    write_recap_template(recap_tmpl)
    write_recap_prompt(recap_prompt, out_json)

    print("\nFertig ✅")
    print(f"- Markdown            : {out_md.resolve()}")
    print(f"- JSON                : {out_json.resolve()}")
    print(f"- Recap-Vorlage (MD)  : {recap_tmpl.resolve()}")
    print(f"- Recap-Prompt (DE)   : {recap_prompt.resolve()}")

if __name__ == "__main__":
    main()
