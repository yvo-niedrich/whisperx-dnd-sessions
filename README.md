# Setup
1. Python installieren.
2. [FFMPEG](https://ffmpeg.org/) installieren
    `choco install ffmpeg`
3. WhisperX installieren (GPU empfohlen, CPU geht auch, aber langsam):
    `pip install git+https://github.com/m-bain/whisperX.git`
    Optional: `pip install python-dotenv`
4. HuggingFace Token für pyannote-Diarization [erstellen](https://huggingface.co/settings/tokens) und speichern
   am besten in `.env` via `HF_TOKEN=hf_km...`

# Execution

```sh
python auto_run.py --help
python auto_run.py audio.mp3
```