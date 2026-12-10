"""Compare les espaces de features : deux morceaux proches se ressemblent-ils ?

    uv run python eval.py [--k 8] [--nn 5]

Pour chaque espace, sur les `nn` plus proches voisins de chaque morceau (distance
euclidienne après la même PCA 30 que map.py) :

- écart de tempo médian (BPM) ;
- part de tonalités compatibles sur la roue Camelot (même numéro, ou ±1 dans la même lettre) ;
- part de voisins partageant un artiste ;
- part de voisins ayant le même style Discogs dominant (argmax des 400 activations EffNet) ;
- silhouette de la coupe Ward à k clusters.

« hasard » tire des voisins au hasard (moyenne de 20 tirages) : c'est le plancher.
Sortie : tableau Markdown à l'écran et out/eval.csv.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from .common import OUT
from .mapping import FEATURES, build_features, load

SPACES = ["handcrafted", "clap", "effnet", "combined", "combined_effnet"]
assert set(SPACES) <= set(FEATURES)


def camelot_ok(a: str, b: str) -> bool:
    na, la, nb, lb = int(a[:-1]), a[-1], int(b[:-1]), b[-1]
    if na == nb:
        return True
    return la == lb and (na - nb) % 12 in (1, 11)


def pair_metrics(df, nbrs):
    """nbrs : (n, nn) indices des voisins de chaque morceau."""
    tempo = df["tempo"].to_numpy()
    cam = df["camelot"].to_numpy()
    artists = [set(a.strip().lower() for a in s.split(";") if a.strip()) for s in df["artist"].fillna("")]
    style = df[[c for c in df.columns if c.startswith("style:")]].to_numpy().argmax(1)
    i = np.repeat(np.arange(len(df)), nbrs.shape[1])
    j = nbrs.ravel()
    return {
        "tempo_gap": float(np.median(np.abs(tempo[i] - tempo[j]))),
        "camelot_ok": float(np.mean([camelot_ok(cam[a], cam[b]) for a, b in zip(i, j)])),
        "same_artist": float(np.mean([bool(artists[a] & artists[b]) for a, b in zip(i, j)])),
        "same_style": float(np.mean(style[i] == style[j])),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sco-mix eval")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--nn", type=int, default=5)
    args = ap.parse_args(argv)

    df = load()
    n = len(df)
    art = df["artist"].fillna("").str.split(";").explode().str.strip().str.lower()
    rec = art[art != ""].groupby(level=0).agg(set)
    counts = art[art != ""].value_counts()
    n_rec = sum(any(counts[a] > 1 for a in s) for s in rec)
    style = df[[c for c in df.columns if c.startswith("style:")]].idxmax(axis=1).str.split("---").str[-1]
    print(f"{n} morceaux ; {n_rec} ont un artiste qui revient ailleurs ; "
          f"styles dominants : {', '.join(f'{s} {v}' for s, v in style.value_counts().head(6).items())}")

    rows = []
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(20):
        nb = np.stack([rng.choice(np.delete(np.arange(n), a), args.nn, replace=False) for a in range(n)])
        draws.append(pair_metrics(df, nb))
    rows.append({"espace": "hasard", **pd.DataFrame(draws).mean().to_dict(), "silhouette": np.nan})

    for which in SPACES:
        X = build_features(df, which)
        Xp = PCA(n_components=min(30, X.shape[1]), random_state=0).fit_transform(X)
        nb = NearestNeighbors(n_neighbors=args.nn + 1).fit(Xp).kneighbors(Xp, return_distance=False)[:, 1:]
        lab = AgglomerativeClustering(n_clusters=args.k, linkage="ward").fit_predict(Xp)
        rows.append({"espace": which, **pair_metrics(df, nb), "silhouette": silhouette_score(Xp, lab)})

    res = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    res.to_csv(OUT / "eval.csv", index=False)

    print(f"\n{args.nn} plus proches voisins, silhouette Ward k={args.k}\n")
    print("| Espace | Écart de tempo médian | Tonalités compatibles | Même artiste | Même style Discogs dominant | Silhouette |")
    print("|---|---|---|---|---|---|")
    for r in res.itertuples():
        sil = "—" if np.isnan(r.silhouette) else f"{r.silhouette:.3f}"
        print(f"| {r.espace} | {r.tempo_gap:.1f} BPM | {r.camelot_ok:.2f} | {r.same_artist:.3f} | {r.same_style:.2f} | {sil} |")


if __name__ == "__main__":
    main()
