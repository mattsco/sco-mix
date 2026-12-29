"""Embedding Discogs-EffNet (Essentia / MTG-UPF) + activations des 400 styles Discogs.

EffNet a été entraîné à prédire les 400 styles Discogs les plus fréquents (Deep House,
Minimal, Tech House, Downtempo…) : contrairement à CLAP, il a vu beaucoup de musique
électronique étiquetée finement. L'avant-dernière couche (1280 d) sert d'embedding,
la sortie sigmoïde donne un score par style, utilisé pour nommer les clusters.

Le modèle tourne en ONNX (`essentia-tensorflow` n'a pas de wheel macOS arm64) ; le
front-end vient du paquet `essentia` simple : `TensorflowInputMusiCNN` (16 kHz, trame
512, pas 256, 96 bandes mel, log10(1 + 10000·x)), découpé en patchs de 128 trames avec
un pas de 62, comme `TensorflowPredictEffnetDiscogs`.

Modèle : models/discogs-effnet-bsdynamic-1.onnx et .json, depuis
https://essentia.upf.edu/models/feature-extractors/discogs-effnet/

Sortie : data/effnet.npz (files, stamps, emb, act) et data/effnet_styles.parquet.
"""
import json
import shutil
import sys
import urllib.request

import numpy as np
import pandas as pd
import onnxruntime as ort
import essentia
import essentia.standard as es

from . import cache
from .common import DATA, ROOT, list_tracks, read_tags, load_windows

MODEL_URL = "https://essentia.upf.edu/models/feature-extractors/discogs-effnet/"
MODEL = ROOT / "models" / "discogs-effnet-bsdynamic-1"
SR = 16000
FRAME, HOP = 512, 256
PATCH, PATCH_HOP = 128, 62


def fetch_model():
    MODEL.parent.mkdir(exist_ok=True)
    for ext in (".onnx", ".json"):
        p = MODEL.with_suffix(ext)
        if not p.exists():
            with urllib.request.urlopen(MODEL_URL + p.name) as r:
                cache.write_atomic(p, lambda f: shutil.copyfileobj(r, f))


def melbands(y: np.ndarray) -> np.ndarray:
    """(n_trames, 96), même découpage que le FrameCutter des algorithmes TensorflowPredict*."""
    inp = es.TensorflowInputMusiCNN()
    frames = es.FrameGenerator(essentia.array(y), frameSize=FRAME, hopSize=HOP,
                               startFromZero=True, validFrameThresholdRatio=1)
    return np.array([inp(f) for f in frames], dtype=np.float32)


def patches(mel: np.ndarray) -> np.ndarray:
    """(n_patchs, 128, 96) ; le dernier patch incomplet est jeté (lastPatchMode='discard')."""
    starts = range(0, len(mel) - PATCH + 1, PATCH_HOP)
    return np.stack([mel[s:s + PATCH] for s in starts]) if len(mel) >= PATCH else np.zeros((0, PATCH, 96), np.float32)


def main(limit: int | None = None):
    essentia.log.warningActive = False
    fetch_model()
    meta = json.loads(MODEL.with_suffix(".json").read_text())
    styles = meta["classes"]
    sess = ort.InferenceSession(str(MODEL.with_suffix(".onnx")), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]  # activations (400), embeddings (1280)

    out = DATA / "effnet.npz"
    data, todo, changed = cache.open_npz(out, list_tracks(), ("emb", "act"))
    files, stamps, embs, acts = data["files"], data["stamps"], data["emb"], data["act"]
    todo = todo[:limit]
    print(cache.summary(len(files), todo, changed, "encoder"), flush=True)

    def save():
        if files:
            cache.write_npz(out, files=np.array(files), stamps=np.array(stamps), emb=np.stack(embs), act=np.stack(acts))

    for i, path in enumerate(todo, 1):
        try:
            stamp = cache.stamp(path)
            windows = load_windows(path, SR, read_tags(path)["duration"])
            x = np.concatenate([patches(melbands(w)) for w in windows])
            if not len(x):
                raise ValueError("morceau trop court")
            act, emb = sess.run(out_names, {in_name: x})
            files.append(path.name)
            stamps.append(stamp)
            embs.append(emb.mean(0))
            acts.append(act.mean(0))
        except Exception as ex:
            print("ERREUR", path.name, repr(ex), flush=True)
        if i % 25 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)}", flush=True)
            save()

    save()
    if not files:
        raise SystemExit("Discogs-EffNet : aucun morceau encodé.")
    st = pd.DataFrame(np.stack(acts), columns=styles)
    st.insert(0, "file", files)
    cache.write_parquet(DATA / "effnet_styles.parquet", st)
    print(f"→ {out} : {np.stack(embs).shape}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
