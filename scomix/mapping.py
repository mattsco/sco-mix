"""Carte 2D (t-SNE et UMAP) + clusters + page HTML (out/<slug>/map.html).

    sco-mix map [--k 8] [--features combined_effnet|effnet|handcrafted|clap|combined]

Le clustering se fait dans l'espace d'origine (réduit par PCA), pas sur les
coordonnées t-SNE : t-SNE déforme les distances et les densités, ses « îlots »
ne sont pas des preuves de clusters. La carte sert à voir, les clusters à couper.
"""
import argparse
import warnings
import json
import re

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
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


FEATURES = ["combined", "clap", "handcrafted", "effnet", "combined_effnet"]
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
        df = df.merge(eff, on="file").merge(st, on="file")
    # Tonalité sur la roue Camelot : deux tonalités voisines se mixent bien
    num = df["camelot"].str[:-1].astype(int)
    df["key_sin"] = np.sin(2 * np.pi * num / 12)
    df["key_cos"] = np.cos(2 * np.pi * num / 12)
    df["log_tempo"] = np.log2(df["tempo"])
    df["year"] = pd.to_numeric(df["date"].str[:4], errors="coerce")
    return df.reset_index(drop=True)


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


def clap_matrix(df, n=30):
    return embedding_matrix(df, "clap", n)


def build_features(df, which):
    if which == "handcrafted":
        return handcrafted_matrix(df)
    if which in ("clap", "effnet"):
        return embedding_matrix(df, which)
    # même poids total pour les deux blocs
    hc = handcrafted_matrix(df)
    emb = embedding_matrix(df, "effnet" if which == "combined_effnet" else "clap")
    hc = hc / np.sqrt((hc**2).sum(1).mean())
    emb = emb / np.sqrt((emb**2).sum(1).mean())
    return np.hstack([hc, emb])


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
    args = ap.parse_args(argv)

    df = load()
    X = build_features(df, args.features)
    print(f"{len(df)} morceaux, {X.shape[1]} dimensions ({args.features})")

    Xp = PCA(n_components=min(30, X.shape[1]), random_state=0).fit_transform(X)
    args.k = min(args.k, max(2, len(df) // 10))  # petites playlists : ~10 morceaux par cluster en moyenne
    for k in range(4, min(17, len(df) // 3), 2):
        lab = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xp)
        print(f"  k={k:2d}  silhouette={silhouette_score(Xp, lab):.3f}")
    labels = AgglomerativeClustering(n_clusters=args.k, linkage="ward").fit_predict(Xp)

    n = len(df)  # petites playlists : la perplexité et le voisinage doivent rester sous n
    tsne = TSNE(n_components=2, perplexity=min(30, max(5, (n - 1) // 3)), init="pca", learning_rate="auto",
                random_state=0).fit_transform(Xp)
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
    df[keep].to_csv(OUT / f"clusters_{args.features}.csv", index=False)

    write_html(df, info, args.features)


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
            "key": f"{r.key} ({r.camelot})", "m": int(r.key_minor), "c": int(r.cluster),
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
