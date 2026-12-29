"""Features « faites main » avec librosa : tempo, tonalité, timbre, brillance, énergie.

Sortie : data/handcrafted.parquet (une ligne par morceau). Reprend là où il s'est arrêté, et refait
les morceaux dont le fichier a changé (voir cache.py).
"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import librosa
from scipy.signal import find_peaks

from . import cache
from .common import DATA, list_tracks, read_tags, load_windows

SR = 22050
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Profils de Krumhansl-Kessler
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
# Roue Camelot (mixage harmonique) : index = tonique (C=0)
CAMELOT_MAJ = ["8B", "3B", "10B", "5B", "12B", "7B", "2B", "9B", "4B", "11B", "6B", "1B"]
CAMELOT_MIN = ["5A", "12A", "7A", "2A", "9A", "4A", "11A", "6A", "1A", "8A", "3A", "10A"]


def estimate_key(chroma_mean: np.ndarray) -> dict:
    scores = []
    for tonic in range(12):
        c = np.roll(chroma_mean, -tonic)
        scores.append((np.corrcoef(c, MAJOR)[0, 1], tonic, "major"))
        scores.append((np.corrcoef(c, MINOR)[0, 1], tonic, "minor"))
    scores.sort(reverse=True)
    best, tonic, mode = scores[0]
    return {
        "key": f"{NOTES[tonic]} {'maj' if mode == 'major' else 'min'}",
        "camelot": (CAMELOT_MAJ if mode == "major" else CAMELOT_MIN)[tonic],
        "key_tonic": tonic,
        "key_minor": int(mode == "minor"),
        "key_strength": float(best),
        "key_margin": float(best - scores[1][0]),
    }


def beat_tempo(env: np.ndarray, hop: int = 512) -> float:
    """Tempo continu par autocorrélation de l'enveloppe d'attaques.

    librosa.feature.tempo ne sort que des valeurs crantées (117,5 / 123,0 / 129,2…) et
    librosa.beat.beat_track segfault ici (numba). On cherche la période L (fractionnaire)
    qui maximise la somme de l'autocorrélation en L, 2L, … 8L : les multiples affinent
    la précision bien en dessous d'une trame. Recherche entre 70 et 180 BPM, avec un
    léger a priori autour de 120 BPM pour trancher entre tempo et double tempo.
    """
    fps = SR / hop
    env = env - env.mean()
    ac = np.correlate(env, env, mode="full")[len(env) - 1:]
    ac /= ac[0] + 1e-9
    lags = np.arange(len(ac))
    bpms = np.arange(70.0, 180.0, 0.05)
    periods = 60.0 * fps / bpms
    score = np.zeros_like(bpms)
    for k in range(1, 9):
        ok = k * periods < len(ac) - 1
        score[ok] += np.interp(k * periods[ok], lags, ac)
    score *= np.exp(-0.5 * (np.log2(bpms / 120.0) / 0.9) ** 2)
    return float(bpms[np.argmax(score)])


def stats(prefix: str, m: np.ndarray, std: bool = True) -> dict:
    m = np.atleast_2d(m)
    d = {f"{prefix}{i}_mean": float(v) for i, v in enumerate(m.mean(axis=1))}
    if std:
        d.update({f"{prefix}{i}_std": float(v) for i, v in enumerate(m.std(axis=1))})
    return d


def analyse(path):
    warnings.filterwarnings("ignore")
    stamp = cache.stamp(path)   # avant la lecture : un fichier modifié pendant l'analyse sera refait
    meta = read_tags(path)
    windows = load_windows(path, SR, meta["duration"])
    y = np.concatenate(windows)

    # Rythme : tempo par fenêtre puis médiane (robuste aux breaks)
    tempos, pulse = [], []
    for w in windows:
        env = librosa.onset.onset_strength(y=w, sr=SR)
        tempos.append(beat_tempo(env))
        pulse.append(float(librosa.beat.plp(onset_envelope=env, sr=SR).mean()))
    env = librosa.onset.onset_strength(y=y, sr=SR)

    S = np.abs(librosa.stft(y))
    mel = librosa.feature.melspectrogram(S=S**2, sr=SR)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=20)
    y_harm = librosa.effects.harmonic(y)
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=SR)
    chroma_mean = chroma.mean(axis=1)
    tonnetz = librosa.feature.tonnetz(chroma=chroma)
    rms = librosa.feature.rms(S=S)[0]

    row = dict(meta) | dict(zip(cache.STAMP, stamp))
    row.update(estimate_key(chroma_mean))
    row.update({
        "tempo": float(np.median(tempos)),
        "tempo_spread": float(np.ptp(tempos)),
        "pulse_clarity": float(np.mean(pulse)),
        # find_peaks plutôt que librosa.onset.onset_detect, dont le peak_pick numba segfault ici
        "onset_rate": float(len(find_peaks(env, height=env.mean() + env.std(), distance=3)[0]) / (len(y) / SR)),
        "onset_mean": float(env.mean()),
        "rms_mean": float(rms.mean()),
        "rms_std": float(rms.std()),
        "harmonic_ratio": float(np.sum(y_harm**2) / (np.sum(y**2) + 1e-9)),
        "centroid_mean": float(librosa.feature.spectral_centroid(S=S, sr=SR).mean()),
        "bandwidth_mean": float(librosa.feature.spectral_bandwidth(S=S, sr=SR).mean()),
        "rolloff_mean": float(librosa.feature.spectral_rolloff(S=S, sr=SR).mean()),
        "flatness_mean": float(librosa.feature.spectral_flatness(S=S).mean()),
        "zcr_mean": float(librosa.feature.zero_crossing_rate(y).mean()),
    })
    row.update(stats("mfcc", mfcc))
    row.update(stats("chroma", np.roll(chroma, -row["key_tonic"], axis=0), std=False))  # relatif à la tonique
    row.update(stats("contrast", librosa.feature.spectral_contrast(S=S, sr=SR), std=False))
    row.update(stats("tonnetz", tonnetz, std=False))
    return row


def main(limit: int | None = None):
    DATA.mkdir(exist_ok=True)
    out = DATA / "handcrafted.parquet"
    done, todo, changed = cache.open_table(out, list_tracks())
    todo = todo[:limit]
    print(cache.summary(len(done), todo, changed, "analyser"), flush=True)

    rows, errors = [], []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(analyse, p): p for p in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                rows.append(fut.result())
            except Exception as e:  # un fichier illisible ne doit pas tout arrêter
                errors.append((futs[fut].name, repr(e)))
            if i % 25 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)
                cache.write_parquet(out, pd.concat([done, pd.DataFrame(rows)], ignore_index=True))
    for name, err in errors:
        print("ERREUR", name, err)
    df = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
    cache.write_parquet(out, df)
    print(f"→ {out} : {len(df)} morceaux, {df.shape[1]} colonnes")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
