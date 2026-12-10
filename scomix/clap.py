"""Embedding CLAP (LAION, version entraînée sur de la musique) + étiquettes zéro-shot.

CLAP projette l'audio et le texte dans le même espace : l'embedding audio (512 d)
sert à la carte, et la similarité avec des phrases (« a deep house track », « a dark
track »…) donne des étiquettes de genre / humeur sans entraînement, pour nommer les
clusters.

Sortie : data/clap.npz (file, emb) et data/clap_tags.parquet.
"""
import sys
import warnings

import numpy as np
import pandas as pd
import torch
from transformers import ClapModel, ClapProcessor

from .common import DATA, list_tracks, read_tags, load_windows

MODEL = "laion/larger_clap_music"
SR = 48000
CHUNK = 10 * SR  # CLAP travaille sur des extraits de 10 s

GENRES = [
    "deep house", "minimal techno", "melodic techno", "tech house", "techno", "dub techno",
    "acid house", "nu disco", "disco", "funk", "soul", "jazz", "afro house", "electronica",
    "ambient", "downtempo", "trip hop", "indie dance", "synth pop", "pop", "hip hop",
    "uk garage", "drum and bass", "broken beat", "classical", "folk", "rock",
]
MOODS = [
    "dark", "melancholic", "dreamy", "hypnotic", "groovy", "euphoric", "uplifting",
    "sensual", "energetic", "calm", "warm", "cold", "nostalgic", "tense",
]
TEXTURE = [
    "with vocals", "instrumental", "with piano", "with saxophone", "with strings",
    "with acoustic guitar", "with synth pads", "with a heavy bassline", "with percussion",
]
PROMPTS = (
    [("genre", g, f"a {g} track") for g in GENRES]
    + [("mood", m, f"a {m} song") for m in MOODS]
    + [("texture", t, f"a song {t}") for t in TEXTURE]
)


def as_tensor(out):
    # transformers 5 renvoie parfois un ModelOutput au lieu d'un tenseur
    return out if isinstance(out, torch.Tensor) else out.pooler_output


def main(limit: int | None = None):
    warnings.filterwarnings("ignore")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = ClapModel.from_pretrained(MODEL).to(device).eval()
    proc = ClapProcessor.from_pretrained(MODEL)

    with torch.no_grad():
        t = proc(text=[p[2] for p in PROMPTS], return_tensors="pt", padding=True).to(device)
        text_emb = torch.nn.functional.normalize(as_tensor(model.get_text_features(**t)), dim=-1)

    out = DATA / "clap.npz"
    prev = dict(np.load(out, allow_pickle=True)) if out.exists() else {"files": np.array([]), "emb": np.zeros((0, 512))}
    seen = set(prev["files"].tolist())
    todo = [p for p in list_tracks() if p.name not in seen][:limit]
    print(f"{len(seen)} déjà faits, {len(todo)} à encoder sur {device}", flush=True)

    files, embs = list(prev["files"]), list(prev["emb"])
    for i, path in enumerate(todo, 1):
        try:
            windows = load_windows(path, SR, read_tags(path)["duration"])
            chunks = [w[s:s + CHUNK] for w in windows for s in range(0, max(1, len(w) - CHUNK // 2), CHUNK)]
            chunks = [c for c in chunks if len(c) > SR * 3]
            with torch.no_grad():
                a = proc(audio=chunks, sampling_rate=SR, return_tensors="pt").to(device)
                e = torch.nn.functional.normalize(as_tensor(model.get_audio_features(**a)), dim=-1)
            emb = torch.nn.functional.normalize(e.mean(0), dim=-1)
            files.append(path.name)
            embs.append(emb.cpu().numpy())
        except Exception as ex:
            print("ERREUR", path.name, repr(ex), flush=True)
        if i % 25 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)}", flush=True)
            np.savez(out, files=np.array(files), emb=np.stack(embs))

    emb = np.stack(embs)
    np.savez(out, files=np.array(files), emb=emb)
    sims = emb @ text_emb.cpu().numpy().T
    tags = pd.DataFrame(sims, columns=[f"{k}:{n}" for k, n, _ in PROMPTS])
    tags.insert(0, "file", files)
    tags.to_parquet(DATA / "clap_tags.parquet")
    print(f"→ {out} : {emb.shape}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
