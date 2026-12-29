"""Chemins, liste des morceaux et lecture des fenêtres audio."""
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa
from mutagen import File as MutagenFile

from .config import CFG

ROOT = CFG.root
DATA = CFG.data_dir          # cache d'analyse partagé (features, embeddings)
PL = CFG.playlist_dir        # données de la playlist en cours (tracks.parquet, route_table.json)
OUT = CFG.out_dir
WEB = Path(__file__).parent / "web"
AUDIO_EXT = {".flac", ".mp3", ".m4a", ".wav", ".ogg"}

# Trois fenêtres de 30 s, à 20 %, 50 % et 80 % du morceau : on évite l'intro et
# l'outro (souvent des boucles de batterie seules en house) et on couvre le corps.
WINDOW_POS = (0.2, 0.5, 0.8)
WINDOW_SEC = 30.0


def list_tracks() -> list[Path]:
    """Fichiers audio à analyser.

    Après `sco-mix fetch` : les morceaux de la playlist Music Assistant (data/playlists/<slug>/tracks.parquet),
    retrouvés sur le disque local par `audio_root`. Sinon : tous les fichiers de `audio_dir`.
    La clé d'un morceau dans toute l'analyse est son nom de fichier : à nom égal, seul le premier est gardé.
    """
    tracks = PL / "tracks.parquet"
    if tracks.exists():
        import pandas as pd
        df = pd.read_parquet(tracks)
        paths = [Path(p) for p in df["local_path"] if p]
        return unique_names(sorted(p for p in paths if p.exists()))
    if CFG.audio_dir is None:
        raise SystemExit(f"Ni {tracks} (sco-mix fetch) ni audio_dir dans sco-mix.toml.")
    return sorted(p for p in CFG.audio_dir.iterdir() if p.suffix.lower() in AUDIO_EXT)


def unique_names(paths: list[Path]) -> list[Path]:
    first = {}
    for p in paths:
        first.setdefault(p.name, p)
    return list(first.values())


def read_tags(path: Path) -> dict:
    f = MutagenFile(path, easy=True)
    tags = dict(f.tags or {}) if f is not None else {}

    def first(*keys):
        for k in keys:
            v = tags.get(k)
            if v:
                return str(v[0])
        return ""

    return {
        "file": path.name,
        "title": first("title") or path.stem,
        "artist": first("artist", "albumartist"),
        "album": first("album"),
        "genre": first("genre"),
        "date": first("date"),
        "isrc": first("isrc"),
        "duration": float(f.info.length) if f is not None else 0.0,
    }


def ffmpeg_load(path: Path, sr: int, offset: float = 0.0, duration: float | None = None) -> np.ndarray:
    """Décodage par ffmpeg (M4A, MP3) : libsndfile ne lit pas l'AAC et librosa 1.0 n'a plus audioread."""
    cmd = ["ffmpeg", "-v", "error", "-ss", str(offset)]
    if duration:
        cmd += ["-t", str(duration)]
    cmd += ["-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, dtype=np.float32).copy()


def load_windows(path: Path, sr: int, duration: float) -> list[np.ndarray]:
    """Renvoie les fenêtres mono à `sr` Hz (moins si le morceau est court)."""
    if duration <= WINDOW_SEC * 1.5:
        return [ffmpeg_load(path, sr)]
    out = []
    for pos in WINDOW_POS:
        start = max(0.0, min(duration - WINDOW_SEC, duration * pos - WINDOW_SEC / 2))
        if path.suffix.lower() in {".flac", ".wav", ".ogg"}:
            # soundfile sait se positionner sans tout décoder
            info = sf.info(path)
            frames = int(WINDOW_SEC * info.samplerate)
            y, file_sr = sf.read(path, start=int(start * info.samplerate), frames=frames,
                                 dtype="float32", always_2d=True)
            y = y.mean(axis=1)
            if file_sr != sr:
                y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
        else:
            y = ffmpeg_load(path, sr, start, WINDOW_SEC)
        out.append(y)
    return out


def path_index() -> dict[str, Path]:
    """Nom de fichier (clé d'analyse) → chemin local, pour la page."""
    return {p.name: p for p in list_tracks()}
