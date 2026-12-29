"""Carte 2D (t-SNE et UMAP) + clusters + page HTML (out/<slug>/map.html).

    sco-mix map [--k 8] [--features dj|combined_effnet|effnet|handcrafted|clap|combined]
    sco-mix map --dims 3 [--seeds 3]   essai 3D : voisinages gardés par t-SNE 2D et 3D, rien n'est écrit

Le clustering se fait dans l'espace d'origine (réduit par PCA), pas sur les
coordonnées t-SNE : t-SNE déforme les distances et les densités, ses « îlots »
ne sont pas des preuves de clusters. La carte sert à voir, les clusters à couper.

`--dims 3` est un essai à côté de la carte 2D, qui reste celle du suiveur : t-SNE à 3 dimensions (mêmes
features, même PCA, même perplexité), comparé à la 2D sur la conservation des voisins de l'espace de
départ (la PCA 30) : rappel des k plus proches voisins (k = 5, 10, 20) et `trustworthiness`, sur
plusieurs graines (avec init="pca", celle de la carte, la graine ne change rien : les graines ne varient
qu'avec init="random", affiché aussi). En 3D, exagération du début à 2 au lieu de 12 (voir TSNE_3D). Il n'écrit aucun fichier ; la table 3D vient de `sco-mix routes --dims 3`.
"""
import argparse
import warnings
import json
import re

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import umap

warnings.filterwarnings("ignore", module="umap")  # avertissements n_jobs / layout sans conséquence
warnings.filterwarnings("ignore", message=".*n_jobs.*")

from .common import DATA, OUT, PL, WEB, path_index
from .config import CFG

# Groupes de features faites main ; chaque groupe pèse autant qu'une seule feature × √n,
# sinon les 40 colonnes de MFCC écraseraient le tempo.
GROUPS = {
    "rythme": ["log_tempo", "pulse_clarity", "onset_rate", "onset_mean"],
    "energie": ["rms_mean", "rms_std", "harmonic_ratio"],
    "brillance": ["centroid_mean", "bandwidth_mean", "rolloff_mean", "flatness_mean", "zcr_mean"],
    "timbre": [f"mfcc{i}_mean" for i in range(20)] + [f"mfcc{i}_std" for i in range(20)],
    "harmonie": [f"chroma{i}_mean" for i in range(12)] + [f"tonnetz{i}_mean" for i in range(6)],
    "contraste": [f"contrast{i}_mean" for i in range(7)],
    "tonalite": ["key_sin", "key_cos", "key_minor"],
}


FEATURES = ["combined", "clap", "handcrafted", "effnet", "combined_effnet", "dj"]

# Espace « dj » : deux voisins doivent pouvoir se mixer longuement dans Smart Fades, qui ne fait un
# mix long que si les tempos sont à moins de 8 % et les tonalités compatibles sur la roue Camelot
# (lues par S-KEY, voir keys.py). Trois blocs : EffNet (PCA 30, norme quadratique moyenne 1), tempo,
# tonalité. Poids choisis avec `sco-mix eval` sur les deux playlists (voir le README).
DJ_TEMPO = 0.4   # distance ajoutée par 2,5 % d'écart de tempo (ce qu'un DJ tolère pour un fondu propre)
DJ_KEY = 1.0     # rayon de la roue Camelot : ±1 case = 0,52, cases opposées = 2
DJ_MODE = 0.52   # A ↔ B (relative majeure / mineure, même numéro) : autant que ±1 case
# Part de la playlist qui peut manquer de tonalité S-KEY (celle de librosa la remplace), et minimum en morceaux
SKEY_MISSING = 0.05
SKEY_MISSING_MIN = 3
# Pour nommer un cluster, on ne garde que les styles Discogs qui pèsent dans la playlist :
# centrer-réduire un style quasi absent (Polka, Grindcore…) ferait ressortir du bruit.
N_STYLES = 60


def load() -> pd.DataFrame:
    df = pd.read_parquet(DATA / "handcrafted.parquet")
    if (PL / "tracks.parquet").exists():  # seulement les morceaux de la playlist en cours
        keep = set(pd.read_parquet(PL / "tracks.parquet")["file"])
        df = df[df["file"].isin(keep)]
        if len(df) < len(keep):
            msg = f"{len(keep) - len(df)} morceaux de la playlist sur {len(keep)} ne sont pas analysés"
            if len(df) < 10:
                raise SystemExit(msg + " : lance d'abord `sco-mix analyze` (avec le même -p).")
            print("attention :", msg, "— ils seront absents de la carte (sco-mix analyze)")
    if (DATA / "clap.npz").exists():  # CLAP est optionnel (sco-mix analyze --clap)
        z = np.load(DATA / "clap.npz", allow_pickle=True)
        if set(df["file"]) <= set(z["files"]):   # seulement s'il couvre toute la playlist
            clap = pd.DataFrame({"file": z["files"], "clap": list(z["emb"])})
            tags = pd.read_parquet(DATA / "clap_tags.parquet")
            df = df.merge(clap, on="file").merge(tags, on="file")
        else:
            print("CLAP ignoré : pas calculé pour toute la playlist (sco-mix analyze --clap)")
    if (DATA / "effnet.npz").exists():
        z = np.load(DATA / "effnet.npz", allow_pickle=True)
        eff = pd.DataFrame({"file": z["files"], "effnet": list(z["emb"])})
        st = pd.read_parquet(DATA / "effnet_styles.parquet")
        st = st.rename(columns={c: f"style:{c}" for c in st.columns if c != "file"})
        n = len(df)
        df = df.merge(eff, on="file").merge(st, on="file")
        if len(df) < n:
            print(f"attention : {n - len(df)} morceaux sans Discogs-EffNet — ils seront absents de la carte (sco-mix analyze)")
    # Tonalité sur la roue Camelot : deux tonalités voisines se mixent bien
    num = df["camelot"].str[:-1].astype(int)
    df["key_sin"] = np.sin(2 * np.pi * num / 12)
    df["key_cos"] = np.cos(2 * np.pi * num / 12)
    df["log_tempo"] = np.log2(df["tempo"])
    if (DATA / "keys.parquet").exists():   # tonalité S-KEY (celle de Smart Fades) et EDMA, keys.py
        k = pd.read_parquet(DATA / "keys.parquet")
        df = add_skey(df, k[["file", "skey", "skey_camelot", "skey_p", "edma_camelot"]])
    df["year"] = pd.to_numeric(df["date"].str[:4], errors="coerce")
    return df.reset_index(drop=True)


def add_skey(df, k):
    """Ajoute les tonalités S-KEY. Quelques morceaux sans S-KEY (fichier que l'analyse a refusé) prennent la
    tonalité Krumhansl de librosa, moins sûre, plutôt que de bloquer toute la playlist ; `skey` et
    `edma_camelot` y restent vides. Au-delà, c'est l'analyse qui n'a pas été finie : S-KEY est ignoré."""
    missing = df.loc[~df["file"].isin(k["file"]), "file"].tolist()
    if len(missing) > max(SKEY_MISSING_MIN, SKEY_MISSING * len(df)):
        print(f"tonalités S-KEY ignorées : {len(missing)} morceaux sur {len(df)} n'en ont pas (sco-mix analyze)")
        return df
    df = df.merge(k, on="file", how="left")
    df["skey_camelot"] = df["skey_camelot"].fillna(df["camelot"])
    if missing:
        print(f"attention : {len(missing)} morceaux sans tonalité S-KEY, celle de librosa la remplace : {', '.join(missing)}")
    return df


def handcrafted_matrix(df):
    blocks = []
    for cols in GROUPS.values():
        x = StandardScaler().fit_transform(df[cols].to_numpy(float))
        blocks.append(x / np.sqrt(len(cols)))
    return np.hstack(blocks)


def embedding_matrix(df, col, n=30):
    x = np.stack(df[col].to_numpy())
    x = PCA(n_components=n, random_state=0).fit_transform(x - x.mean(0))
    return x / np.linalg.norm(x, axis=1, keepdims=True).mean()


def camelot_xyz(camelots, mode=DJ_MODE):
    """Case Camelot → point : numéro sur un cercle de rayon 1, lettre (A mineur, B majeur) sur un axe."""
    c = pd.Series(camelots).reset_index(drop=True)
    th = 2 * np.pi * c.str[:-1].astype(int).to_numpy() / 12
    minor = (c.str[-1] == "A").to_numpy(float)
    return np.stack([np.cos(th), np.sin(th), mode * (minor - 0.5)], axis=1)


def dj_matrix(df):
    if "skey_camelot" not in df:
        raise SystemExit("espace dj : trop de tonalités S-KEY absentes, lance d'abord `sco-mix analyze` (même -p).")
    emb = embedding_matrix(df, "effnet")
    emb = emb / np.sqrt((emb**2).sum(1).mean())
    t = np.log2(df["tempo"].to_numpy()) / np.log2(1.025)   # en tolérances de 2,5 %
    return np.hstack([emb, DJ_TEMPO * (t - np.median(t))[:, None], DJ_KEY * camelot_xyz(df["skey_camelot"])])


def clap_matrix(df, n=30):
    return embedding_matrix(df, "clap", n)


def build_features(df, which):
    if which == "handcrafted":
        return handcrafted_matrix(df)
    if which in ("clap", "effnet"):
        return embedding_matrix(df, which)
    if which == "dj":
        return dj_matrix(df)
    # même poids total pour les deux blocs
    hc = handcrafted_matrix(df)
    emb = embedding_matrix(df, "effnet" if which == "combined_effnet" else "clap")
    hc = hc / np.sqrt((hc**2).sum(1).mean())
    emb = emb / np.sqrt((emb**2).sum(1).mean())
    return np.hstack([hc, emb])


def reduce(X):
    """PCA à 30 dimensions : l'espace des voisins, des clusters et de t-SNE."""
    return PCA(n_components=min(30, X.shape[1]), random_state=0).fit_transform(X)


# En 3D, l'exagération du début (12 par défaut) fige la petite playlist (53 morceaux) dans un mauvais minimum :
# KL 1,55 contre 0,34 en 2D, rappel des 5 voisins 0,23 contre 0,53. À 2, la 3D garde mieux les voisins que
# la 2D sur les deux playlists (sur la grande, 2 ou 12 donnent la même carte, à 0,01 près).
TSNE_3D = {"early_exaggeration": 2.0, "max_iter": 3000}


def tsne_xy(Xp, dims=2, seed=0, init="pca"):
    n = len(Xp)  # petites playlists : la perplexité doit rester sous n
    extra = TSNE_3D if dims == 3 else {}
    return TSNE(n_components=dims, perplexity=min(30, max(5, (n - 1) // 3)), init=init, learning_rate="auto",
                random_state=seed, **extra).fit_transform(Xp)


def knn_recall(Xp, Y, k):
    """Part des k plus proches voisins de chaque morceau dans l'espace de départ qui le restent sur la carte."""
    a = NearestNeighbors(n_neighbors=k).fit(Xp).kneighbors(return_distance=False)
    b = NearestNeighbors(n_neighbors=k).fit(Y).kneighbors(return_distance=False)
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(a, b)]))


def neighbourhoods(Xp, dims=(2, 3), seeds=(0, 1, 2), inits=("pca", "random"), ks=(5, 10, 20)) -> pd.DataFrame:
    """Voisinages gardés par t-SNE, par nombre de dimensions, initialisation et graine."""
    rows = []
    for init in inits:
        for d in dims:
            for s in seeds:
                Y = tsne_xy(Xp, d, s, init)
                rows.append({"dims": d, "init": init, "seed": s,
                             **{f"recall@{k}": knn_recall(Xp, Y, k) for k in ks},
                             **{f"trust@{k}": trustworthiness(Xp, Y, n_neighbors=k) for k in ks}})
    return pd.DataFrame(rows)


def neighbourhood_report(Xp, seeds=3):
    res = neighbourhoods(Xp, seeds=tuple(range(seeds)))
    cols = [c for c in res.columns if "@" in c]
    g = res.groupby(["init", "dims"])[cols]
    m, sd = g.mean(), g.std().fillna(0.0)
    print(f"\nVoisinages de l'espace de départ (PCA {Xp.shape[1]}) gardés par t-SNE, {seeds} graines (moyenne ± écart type)\n")
    print("| init | dims | " + " | ".join(cols) + " |")
    print("|---" * (len(cols) + 2) + "|")
    for (init, d), r in m.iterrows():
        print(f"| {init} | {d}D | " + " | ".join(f"{r[c]:.3f} ± {sd.loc[(init, d), c]:.3f}" for c in cols) + " |")
    return res


def style_zscores(df):
    """Styles Discogs centrés-réduits sur la playlist, limités aux N_STYLES plus présents."""
    cols = [c for c in df.columns if c.startswith("style:")]
    if not cols:
        return None
    cols = df[cols].mean().nlargest(N_STYLES).index
    return (df[cols] - df[cols].mean()) / df[cols].std()


def style_label(col):
    return col.removeprefix("style:").split("---")[-1]


def name_clusters(df, labels):
    """Nom d'un cluster = ce qui le distingue du reste de la playlist."""
    tagcols = [c for c in df.columns if re.match(r"(genre|mood|texture):", c)]
    zt = (df[tagcols] - df[tagcols].mean()) / df[tagcols].std()
    zs = style_zscores(df)
    info = {}
    for c in sorted(set(labels)):
        m = labels == c
        sub = df[m]
        mean = zt[m].mean()
        top = lambda kind, n: [k.split(":")[1] for k in mean.filter(like=f"{kind}:").sort_values(ascending=False).index[:n]]
        artists = sub["artist"].str.split(";").explode().str.strip().value_counts().head(4).index.tolist()
        styles = [] if zs is None else [style_label(k) for k in zs[m].mean().nlargest(3).index]
        # les styles Discogs nomment mieux la musique électronique que les phrases CLAP
        label = " / ".join(styles) if styles else " / ".join(top("genre", 2))
        info[int(c)] = {
            "n": int(m.sum()),
            "styles": styles,
            "genres": top("genre", 3),
            "moods": top("mood", 2),
            "texture": top("texture", 2),
            "tempo": float(sub["tempo"].median()),
            "minor": float(sub["key_minor"].mean()),
            "artists": artists,
            "name": f"{label} · {', '.join(top('mood', 2))} · {sub['tempo'].median():.0f} BPM",
        }
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sco-mix map")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--features", default=CFG.features, choices=FEATURES)
    ap.add_argument("--dims", type=int, default=2, choices=(2, 3),
                    help="3 : essai t-SNE 3D, compare les voisinages gardés en 2D et en 3D et n'écrit rien")
    ap.add_argument("--seeds", type=int, default=3, help="--dims 3 : graines par configuration")
    args = ap.parse_args(argv)

    df = load()
    X = build_features(df, args.features)
    print(f"{len(df)} morceaux, {X.shape[1]} dimensions ({args.features})")

    Xp = reduce(X)
    if args.dims == 3:
        neighbourhood_report(Xp, args.seeds)
        print("\nRien d'écrit : la table 3D vient de `sco-mix routes --dims 3`.")
        return
    args.k = min(args.k, max(2, len(df) // 10))  # petites playlists : ~10 morceaux par cluster en moyenne
    for k in range(4, min(17, len(df) // 3), 2):
        lab = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xp)
        print(f"  k={k:2d}  silhouette={silhouette_score(Xp, lab):.3f}")
    labels = AgglomerativeClustering(n_clusters=args.k, linkage="ward").fit_predict(Xp)

    n = len(df)  # petites playlists : la perplexité et le voisinage doivent rester sous n
    tsne = tsne_xy(Xp)
    um = umap.UMAP(n_neighbors=min(15, n - 1), min_dist=0.15, random_state=0).fit_transform(Xp)

    info = name_clusters(df, labels)
    for c, d in sorted(info.items(), key=lambda kv: -kv[1]["n"]):
        print(f"  [{c}] {d['n']:3d}  {d['name']}  — {', '.join(d['artists'][:3])}")

    OUT.mkdir(parents=True, exist_ok=True)
    df["cluster"] = labels
    df["tsne_x"], df["tsne_y"] = tsne.T
    df["umap_x"], df["umap_y"] = um.T
    keep = ["file", "title", "artist", "genre", "year", "tempo", "key", "camelot", "key_minor",
            "cluster", "tsne_x", "tsne_y", "umap_x", "umap_y"]
    keep += [c for c in ("skey", "skey_camelot") if c in df]
    df[keep].to_csv(OUT / f"clusters_{args.features}.csv", index=False)

    write_html(df, info, args.features)


def key_label(r):
    """Tonalité affichée : celle de S-KEY (lue par Smart Fades) si elle est calculée, sinon Krumhansl."""
    if isinstance(getattr(r, "skey", None), str):
        note, mode = r.skey.split()
        return f"{note} {'min' if mode == 'minor' else 'maj'} ({r.skey_camelot})"
    return f"{r.key} ({r.camelot})"


def key_minor(r):
    if isinstance(getattr(r, "skey", None), str):
        return int(r.skey.endswith("minor"))
    return int(r.key_minor)


def write_html(df, info, which):
    paths = path_index()
    # style Discogs-EffNet de chaque morceau : le plus activé, et les 3 premiers pour l'info-bulle
    scols = [c for c in df.columns if c.startswith("style:")]
    short = lambda c: c.split("---")[-1]
    if scols:
        A = df[scols].to_numpy(float)
        top3 = [[short(scols[j]) for j in row] for row in np.argsort(-A, axis=1)[:, :3]]
    else:
        top3 = [[] for _ in range(len(df))]
    points = [
        {
            "f": str(paths.get(r.file, r.file)), "t": r.title, "a": r.artist, "g": r.genre,
            "y": None if pd.isna(r.year) else int(r.year), "bpm": round(r.tempo, 1),
            "key": key_label(r), "m": key_minor(r), "c": int(r.cluster),
            "tx": round(r.tsne_x, 3), "ty": round(r.tsne_y, 3), "ux": round(r.umap_x, 3), "uy": round(r.umap_y, 3),
            "st": top3[k],
        }
        for k, r in enumerate(df.itertuples())
    ]
    html = (WEB / "template.html").read_text().replace("{{TITLE}}", CFG.playlist or "Playlist")
    html = html.replace("/*DATA*/", json.dumps({"points": points, "clusters": info, "features": which}, ensure_ascii=False))
    out = OUT / "map.html"
    out.write_text(html)
    print(f"→ {out}")


if __name__ == "__main__":
    main()
