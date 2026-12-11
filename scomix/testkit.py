"""Jeu de test synthétique pour vérifier les transitions sur un vrai lecteur.

Huit morceaux simples : grosse caisse sur chaque temps (plus forte sur le premier de la mesure),
clap sur 2 et 4, charleston entre les temps, un accord tenu et un arpège propres à chaque
morceau. Pas d'intro creuse : dès la première seconde, on entend tout.

Les morceaux impairs sont entièrement à gauche, les pairs entièrement à droite : au casque,
la durée du mix s'entend comme le temps où les deux oreilles jouent ensemble.

À l'écoute :
- un blanc = les deux oreilles se taisent ;
- un enchaînement sans mix = le son saute d'une oreille à l'autre d'un coup ;
- un beat mal calé = chaque temps sonne en galop (deux coups rapprochés, un par oreille) ;
- un mix réussi = les deux oreilles jouent un moment, un seul coup par temps.

Les transitions visent les cas du planificateur de Smart Fades (Music Assistant 2.10) :

    01 → 02   120 → 120 BPM, la maj → fa# min (relatives)   calage pur, mix long
    02 → 03   120 → 124 BPM (3,3 %), voisines              étirement progressif du tempo
    03 → 04   124 → 128 BPM (3,2 %), tonalités opposées     mix plus court
    04 → 05   128 → 140 BPM (9,4 %)                          au-delà de 8 % : fondu court
    05 → 06   44,1 → 96 kHz                                  changement de fréquence en flux continu
    06 → 07   vers un morceau sans analyse                   fondu standard (8 s)
    07 → 08   deux morceaux sans analyse                     fondu standard

Pour que 07 et 08 restent sans analyse, ne pas les jouer pendant la passe d'analyse.

    sco-mix testkit gen [--out out/testkit]   les 8 FLAC (à copier dans la bibliothèque de Music Assistant)
    sco-mix testkit table                      la table de routes du jeu (après le scan de Music Assistant)
"""
import argparse
import json
import os
import time

import numpy as np
import soundfile as sf

from .common import CFG, DATA

NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# n, bpm, tonique, mode, fréquence d'échantillonnage, à analyser
TRACKS = [
    (1, 120, "A", "maj", 44100, True),
    (2, 120, "F#", "min", 44100, True),
    (3, 124, "B", "min", 44100, True),
    (4, 128, "F", "maj", 44100, True),
    (5, 140, "C", "maj", 44100, True),
    (6, 140, "G", "maj", 96000, True),
    (7, 120, "D", "maj", 44100, False),
    (8, 120, "A", "maj", 44100, False),
]
BARS = 64
FOLDER = "sco-mix test"
PLAYLIST = "sco-mix test"


def filename(n, bpm, root, mode, sr):
    hz = "" if sr == 44100 else f" {sr // 1000} kHz"
    return f"sco-mix test {n:02d} - {bpm} BPM {root} {mode}{hz}.flac"


def env(n_samples, sr, tau):
    return np.exp(-np.arange(n_samples) / (tau * sr))


def render(bpm, root, mode, sr, seed, side):
    rng = np.random.default_rng(seed)
    beat = 60.0 / bpm
    n = int(round(BARS * 4 * beat * sr))
    out = np.zeros(n)
    # grosse caisse : sinus qui descend de 120 à 45 Hz
    kl = int(0.35 * sr)
    t = np.arange(kl) / sr
    freq = 45 + 75 * np.exp(-t / 0.03)
    kick = np.sin(2 * np.pi * np.cumsum(freq) / sr) * env(kl, sr, 0.12)
    cl = int(0.12 * sr)
    clap = rng.standard_normal(cl) * env(cl, sr, 0.035)
    hl = int(0.05 * sr)
    hat = np.diff(rng.standard_normal(hl + 1)) * env(hl, sr, 0.012)
    for b in range(BARS * 4):
        s = int(round(b * beat * sr))
        out[s:s + kl] += kick[: n - s] * (1.0 if b % 4 == 0 else 0.8)
        if b % 4 in (1, 3):
            out[s:s + cl] += 0.22 * clap[: n - s]
        h = int(round((b + 0.5) * beat * sr))
        out[h:h + hl] += 0.10 * hat[: max(0, n - h)]
    # accord tenu : tonique, tierce, quinte (+ un peu d'harmonique 2)
    f0 = 220.0 * 2 ** ((NOTES.index(root) - 9) / 12)          # octave autour du la 220
    third = 4 if mode == "maj" else 3
    tt = np.arange(n) / sr
    pad = np.zeros(n)
    for semi in (0, third, 7):
        f = f0 * 2 ** (semi / 12)
        pad += np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(2 * np.pi * 2 * f * tt)
    out += 0.06 * pad
    # arpège en croches, motif propre à chaque morceau : on sait qui joue sans regarder
    notes = [0, third, 7, 12]
    motif = rng.choice(len(notes), size=8)
    pl = int(0.9 * beat / 2 * sr)
    tp = np.arange(pl) / sr
    for e in range(BARS * 8):
        s = int(round(e * beat / 2 * sr))
        if s >= n:
            break
        f = 2 * f0 * 2 ** (notes[motif[e % 8]] / 12)
        tone = (np.sin(2 * np.pi * f * tp) + 0.4 * np.sin(4 * np.pi * f * tp)) * env(pl, sr, 0.09)
        out[s:s + pl] += 0.18 * tone[: n - s]
    fade = int(0.02 * sr)                                    # pas de clic aux bords
    out[:fade] *= np.linspace(0, 1, fade)
    out[-fade:] *= np.linspace(1, 0, fade)
    out *= 0.89 / np.abs(out).max()                          # crête à -1 dBFS
    silent = np.zeros(n)
    return np.stack([out, silent] if side == "L" else [silent, out], axis=1)


def gen(out_dir):
    from mutagen.flac import FLAC
    os.makedirs(out_dir, exist_ok=True)
    for n, bpm, root, mode, sr, _ in TRACKS:
        path = os.path.join(out_dir, filename(n, bpm, root, mode, sr))
        sf.write(path, render(bpm, root, mode, sr, seed=n, side="L" if n % 2 else "R"), sr, subtype="PCM_16" if sr == 44100 else "PCM_24")
        tags = FLAC(path)
        tags["title"] = f"sco-mix test {n:02d} · {bpm} BPM · {root} {mode}" + ("" if sr == 44100 else f" · {sr // 1000} kHz")
        tags["artist"] = "sco-mix testkit"
        # un album par morceau : Music Assistant ne fond jamais deux morceaux du même album
        # (réglage « allow_crossfade_same_album », désactivé par défaut)
        tags["album"] = f"sco-mix test {n:02d}"
        tags["albumartist"] = "sco-mix testkit"
        tags["tracknumber"] = str(n)
        tags["bpm"] = str(bpm)
        tags["initialkey"] = f"{root}{'m' if mode == 'min' else ''}"
        tags.save()
        print(f"{path}  ({sf.info(path).duration:.0f} s)")
    print(f"→ copier {out_dir} dans la bibliothèque de Music Assistant, dossier « {FOLDER} », puis `sco-mix testkit table`")


def table():
    """Table de routes du jeu : une seule route 01 → 08, acceptée dès 8 morceaux en file."""
    from .ma import MusicAssistant
    names = [filename(n, b, r, m, s) for n, b, r, m, s, _ in TRACKS]
    uris = {}
    with MusicAssistant(CFG.ma_url, CFG.ma_token) as ma:
        found = ma.call("music/tracks/library_items", search="sco-mix test", limit=50) or []
        for t in found:
            for pm in t.get("provider_mappings") or []:
                base = os.path.basename(pm.get("item_id", ""))
                if base in names:
                    uris[base] = t["uri"]
    missing = [nm for nm in names if nm not in uris]
    if missing:
        raise SystemExit(f"pas encore dans Music Assistant ({len(missing)}) : {missing[:2]}… — relancer après son scan")
    t = {"playlist": PLAYLIST, "features": "testkit", "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
         "tracks": [uris[nm] for nm in names], "files": names,
         "xy": [[float(i), 0.0] for i in range(len(names))], "roads": [list(range(len(names)))],
         "min_items": len(names)}
    path = os.path.join(DATA, "playlists", "sco-mix-test", "route_table.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(t, open(path, "w"), indent=1)
    print(f"{path} : {len(names)} morceaux, 1 route ; `sco-mix -p \"{PLAYLIST}\" push` pour l'envoyer")


def main(argv):
    ap = argparse.ArgumentParser(prog="sco-mix testkit")
    ap.add_argument("cmd", choices=["gen", "table"])
    ap.add_argument("--out", default=os.path.join(CFG.root, "out", "testkit"))
    a = ap.parse_args(argv)
    gen(a.out) if a.cmd == "gen" else table()
