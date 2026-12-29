"""Compare les espaces de features : deux voisins de la carte s'enchaînent-ils bien en mix ?

    sco-mix [-p "Playlist"] eval [--k 8] [--nn 5]

Deux jeux de paires, mesurés de la même façon :

- les `nn` plus proches voisins de chaque morceau (distance euclidienne après la PCA 30 de la carte) ;
- les **pas des routes** : t-SNE puis grand cycle exactement comme `sco-mix map` et `sco-mix routes` ;
  c'est ce que le suiveur fait jouer.

Pour chaque paire :

- écart de tempo (médiane, en BPM) et part à 2,5 % ou moins, ce qu'un DJ tolère pour un fondu propre ;
- tonalités compatibles sur la roue Camelot (même case, ±1 dans la même lettre, ou relative majeure /
  mineure) selon **S-KEY**, le détecteur de Smart Fades ; et selon **EDMA** (Essentia), un détecteur
  indépendant : un espace qui suit S-KEY doit aussi progresser ici, sinon il n'a appris que S-KEY ;
- même famille de style (styles Discogs-EffNet regroupés : house, tech house, techno, minimal…) ;
- artiste partagé (indépendant de tous les modèles) ;
- **mix long** : tempo à 8 % ou moins et tonalités S-KEY compatibles, la condition de Smart Fades pour
  un mix long (FULL_BLEND) ; sinon il fait un mix plus court, ou un fondu court au-delà de 8 % ;
- **enchaînement** : 0,4 × [tempo ≤ 2,5 %] + 0,4 × [Camelot S-KEY] + 0,2 × [même famille].

Plus la silhouette de la coupe Ward à k clusters (cohérence de la carte). « hasard » tire des paires
au hasard (moyenne de 20 tirages) : c'est le plancher. Sortie : tableaux Markdown et out/<slug>/eval.csv.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from . import routes
from .common import OUT
from .mapping import FEATURES, build_features, load, reduce, tsne_xy

# Familles de styles Discogs (premier motif trouvé dans le nom du style) ; hors musique électronique,
# la famille est le genre Discogs (Pop, Jazz, Funk / Soul…).
FAMILIES = [
    ("tech house", ["Tech House"]),
    ("minimal", ["Minimal", "Microhouse"]),
    ("trance", ["Trance", "Goa"]),
    ("house", ["House"]),
    ("techno", ["Techno", "Industrial", "Acid", "EBM", "Hardcore", "Gabber", "Schranz"]),
    ("breaks / bass", ["Drum n Bass", "Dubstep", "Break", "Garage", "Bassline", "Grime", "Jungle", "Bass",
                       "Footwork", "Juke"]),
    ("disco / synth", ["Disco", "Synth", "Electro", "Hi NRG", "Italo", "Wave", "Dance-pop", "Eurodance"]),
    ("downtempo / ambient", ["Ambient", "Downtempo", "Chill", "Trip Hop", "Dub", "Lo-Fi", "Experimental", "IDM",
                             "Glitch", "Vaporwave", "Leftfield", "Abstract", "Drone", "New Age", "Berlin-School"]),
]
TEMPO_DJ = 1.025      # ±2,5 %
TEMPO_STRETCH = 1.08  # Smart Fades étire le tempo jusqu'à 8 %, au-delà fondu court


def family(style_col: str) -> str:
    genre, style = style_col.removeprefix("style:").split("---")
    if genre != "Electronic":
        return genre
    return next((fam for fam, words in FAMILIES if any(w in style for w in words)), "electronic")


def families(df) -> pd.Series:
    """Famille dominante de chaque morceau : somme des scores EffNet des styles de la famille."""
    cols = [c for c in df.columns if c.startswith("style:")]
    return df[cols].T.groupby([family(c) for c in cols]).sum().T.idxmax(axis=1)


def camelot_ok(a: str, b: str) -> bool:
    na, nb = int(a[:-1]), int(b[:-1])
    d = min((na - nb) % 12, (nb - na) % 12)
    return d == 0 or (a[-1] == b[-1] and d == 1)


def pair_metrics(df, i, j):
    tempo = df["tempo"].to_numpy()
    rel = np.abs(np.log(tempo[i] / tempo[j]))
    dj = rel <= np.log(TEMPO_DJ)
    stretch = rel <= np.log(TEMPO_STRETCH)
    sk = df["skey_camelot"].to_numpy()
    ed = df["edma_camelot"].to_numpy()
    cam = np.array([camelot_ok(sk[a], sk[b]) for a, b in zip(i, j)])
    fam = df["family"].to_numpy()
    same_fam = fam[i] == fam[j]
    artists = [set(a.strip().lower() for a in s.split(";") if a.strip()) for s in df["artist"].fillna("")]
    return {
        "tempo_gap": float(np.median(np.abs(tempo[i] - tempo[j]))),
        "tempo_dj": float(dj.mean()),
        "camelot": float(cam.mean()),
        "camelot_edma": float(np.mean([camelot_ok(ed[a], ed[b]) for a, b in zip(i, j)])),
        "family": float(same_fam.mean()),
        "artist": float(np.mean([bool(artists[a] & artists[b]) for a, b in zip(i, j)])),
        "long_mix": float((stretch & cam).mean()),
        "mix": float(np.mean(0.4 * dj + 0.4 * cam + 0.2 * same_fam)),
    }


def route_steps(Xp, df):
    """Pas du premier cycle, construit comme `sco-mix map` puis `sco-mix routes`."""
    H, _ = routes.hops(tsne_xy(Xp))
    t = routes.cycles(H, df["tempo"].to_numpy(), df["skey_camelot"].tolist(), count=1)[0]
    return np.array(t), np.roll(t, -1)


def available(df, which):
    need = {"clap": "clap", "combined": "clap", "effnet": "effnet", "combined_effnet": "effnet", "dj": "skey_camelot"}
    return need.get(which, "tempo") in df


COLS = [("tempo_gap", "Écart de tempo médian", "{:.1f} BPM"), ("tempo_dj", "Tempo ≤ 2,5 %", "{:.2f}"),
        ("camelot", "Camelot S-KEY", "{:.2f}"), ("camelot_edma", "Camelot EDMA", "{:.2f}"),
        ("family", "Même famille", "{:.2f}"), ("artist", "Même artiste", "{:.3f}"),
        ("long_mix", "Mix long", "{:.2f}"), ("mix", "Enchaînement", "{:.2f}")]


def table(res, prefix, extra=None):
    head = [label for _, label, _ in COLS] + ([extra[1]] if extra else [])
    print("| Espace | " + " | ".join(head) + " |")
    print("|---" * (len(head) + 1) + "|")
    for r in res.to_dict("records"):
        cells = [fmt.format(r[f"{prefix}{key}"]) for key, _, fmt in COLS]
        if extra:
            v = r[extra[0]]
            cells.append("—" if pd.isna(v) else f"{v:.3f}")
        print(f"| {r['espace']} | " + " | ".join(cells) + " |")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sco-mix eval")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--nn", type=int, default=5)
    args = ap.parse_args(argv)

    df = load()
    if "skey_camelot" not in df:
        raise SystemExit("tonalités S-KEY / EDMA absentes : lance d'abord `sco-mix analyze` (même -p).")
    df = df[df["skey"].notna()].reset_index(drop=True)   # on mesure S-KEY et EDMA : sans eux, rien à mesurer
    df["family"] = families(df)
    n = len(df)
    print(f"{n} morceaux ; familles : {', '.join(f'{s} {v}' for s, v in df['family'].value_counts().head(6).items())}")

    rng = np.random.default_rng(0)
    draws = []
    for _ in range(20):
        nb = np.stack([rng.choice(np.delete(np.arange(n), a), args.nn, replace=False) for a in range(n)])
        draws.append(pair_metrics(df, np.repeat(np.arange(n), args.nn), nb.ravel()))
    rnd = pd.DataFrame(draws).mean().to_dict()
    rows = [{"espace": "hasard", **{f"nn_{k}": v for k, v in rnd.items()}, **{f"route_{k}": v for k, v in rnd.items()},
             "silhouette": np.nan}]

    k = min(args.k, max(2, n // 10))
    for which in FEATURES:
        if not available(df, which):
            print(f"{which} ignoré : données absentes")
            continue
        Xp = reduce(build_features(df, which))
        nb = NearestNeighbors(n_neighbors=args.nn + 1).fit(Xp).kneighbors(Xp, return_distance=False)[:, 1:]
        lab = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xp)
        rows.append({"espace": which,
                     **{f"nn_{a}": b for a, b in pair_metrics(df, np.repeat(np.arange(n), args.nn), nb.ravel()).items()},
                     **{f"route_{a}": b for a, b in pair_metrics(df, *route_steps(Xp, df)).items()},
                     "silhouette": silhouette_score(Xp, lab)})

    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "eval.csv", index=False)
    print(f"\n{args.nn} plus proches voisins, silhouette Ward k={k}\n")
    table(res, "nn_", ("silhouette", "Silhouette"))
    print("\nPas des routes (t-SNE, arbre couvrant, routes repliées comme sco-mix routes)\n")
    table(res, "route_")
    print(f"\n→ {OUT / 'eval.csv'}")


if __name__ == "__main__":
    main()
