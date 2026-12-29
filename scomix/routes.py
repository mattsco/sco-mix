"""Grand cycle sur la carte t-SNE → data/playlists/<slug>/route_table.json (suiveur) + out/<slug>/roads.js (page).

    sco-mix routes [--cycles 2] [--spread 0.6] [--restarts 8]
    sco-mix routes --dims 3     essai : cycles sur une carte t-SNE 3D → out/<slug>/route_table_3d.json seulement

Un seul grand cycle passe par **tous** les morceaux, chacun suivi d'un voisin proche sur la carte :
pas de cul-de-sac, pas d'aller-retour, pas de bout de route où le suiveur devrait sauter ailleurs.
C'est un voyageur de commerce (cycle hamiltonien) résolu par recherche locale itérée (scomix/tsp.py :
2-opt + Or-opt sur listes de voisins, doubles ponts locaux, redémarrages).

Coût d'un pas a → b (en distances médianes au plus proche voisin sur la carte, `nn`) :

    h + max(0, h − 2)² + écart de tempo + tonalités incompatibles

- h = distance t-SNE / nn : c'est ce que la carte montre, et sur la carte de l'espace `dj` les voisins
  proches le sont aussi dans l'espace complet (rang médian 3) ; la distance dans l'espace complet,
  elle, ne voit pas les îlots de la carte : un cycle optimisé sur elle fait des sauts de 20 à 48 nn ;
- max(0, h − 2)² : un pas plus long que deux voisins coûte de plus en plus cher. Le cycle évite les
  grands sauts plutôt que de raccourcir le total : il ne garde que les longs pas obligés (pour entrer
  dans un îlot et en sortir) ;
- écart de tempo : nombre de tolérances de 2,5 % au-delà de la première, 2 au plus (au-delà de ~8 %,
  Smart Fades fait de toute façon un fondu court ; sans plafond, sur une petite playlist aux tempos
  étalés, le tempo écrasait la carte) ; tonalités incompatibles sur la roue Camelot (S-KEY, celle de
  Smart Fades) : 1. Ils départagent les pas de même longueur.

Plusieurs cycles (`--cycles`, 2 par défaut) pour que deux soirées ne se ressemblent pas : chaque
nouveau cycle paie `--spread` (0,6 nn) de plus sur chaque arête des cycles précédents. Une pénalité
ajoutée et non multipliée : les longs pas obligés restent les mêmes, le reste change. Le suiveur prend
un cycle par soirée.

L'espace et les coordonnées sont ceux de la carte en cours (out/clusters_<features>.csv,
écrit par `sco-mix map` avec out/map.html) : relancer `sco-mix routes` après `sco-mix map`.

route_table.json contient les identifiants Music Assistant, les positions sur la carte et les
routes (`roads`, listes d'indices) : c'est tout ce dont le suiveur a besoin pour choisir. Chaque route
est ici un **cycle fermé** : son dernier indice répète le premier (un tracé fermé pour le panneau ; le
suiveur reconnaît un cycle à ça). La clé `view` ajoute de quoi dessiner la carte dans le panneau du
suiveur (titre, artiste, style Discogs-EffNet dominant, tempo, tonalité, noms des routes) ; le suiveur
ne s'en sert pas pour choisir.

`--dims 3` (essai, à côté de la 2D qui reste en service) : t-SNE 3D des mêmes features (mapping.tsne_xy),
mêmes cycles et même coût sur ses distances. N'écrit que out/<slug>/route_table_3d.json : même format,
avec `xyz` en plus ([x, y, z] par morceau, centré, dans [-1, 1]) ; `xy` reste la carte 2D. Pas dans
data/playlists/ : le suiveur y lit tous les .json et verrait deux tables pour la même playlist. Il
compare aussi ses cycles à ceux de la table 2D en service, leurs pas mesurés dans l'espace de départ de t-SNE
(PCA 30, en distances médianes au plus proche voisin), la seule mesure commune aux deux cartes.
"""
import argparse
import json
import re
import shutil
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

from . import cache, tsp
from .common import DATA, OUT, PL, WEB
from .config import CFG


N_STYLES = 7   # styles colorés sur la carte du panneau ; les autres sont regroupés en « Autres »
LONG = 2.0     # au-delà de LONG distances au plus proche voisin, un pas coûte en plus le carré de l'excès
TEMPO_W = 1.0  # par tolérance de 2,5 % d'écart de tempo au-delà de la première…
TEMPO_MAX = 2  # …et pas plus de 2 (au-delà de ~8 %, Smart Fades fait un fondu court quoi qu'il arrive)
KEY_W = 1.0    # tonalités incompatibles sur la roue Camelot


def view_data(df, roads, tempo, cam) -> dict:
    """Ce que le panneau du suiveur affiche : style Discogs-EffNet dominant de chaque morceau, etc."""
    st = pd.read_parquet(DATA / "effnet_styles.parquet").set_index("file").reindex(df["file"])
    short = [c.split("---")[-1] for c in st.columns]
    order = np.argsort(-np.nan_to_num(st.to_numpy(float), nan=-1.0), axis=1)[:, :3]
    top = [short[o[0]] for o in order]
    styles = pd.Series(top).value_counts().index[:N_STYLES].tolist()
    rank = {s: i for i, s in enumerate(styles)}
    text = lambda col: [("" if pd.isna(v) else str(v)) for v in df[col]] if col in df else [""] * len(df)
    return {
        "styles": styles + ["Autres"],
        "style": [rank.get(s, len(styles)) for s in top],
        "top3": [[short[j] for j in o] for o in order],
        "title": text("title"),
        "artist": text("artist"),
        "bpm": [round(float(x), 1) for x in tempo],
        "camelot": [str(c) for c in cam],
        "road_names": [r["name"] for r in roads],
    }


def camelot_ok(a: str, b: str) -> bool:
    na, nb = int(a[:-1]), int(b[:-1])
    d = min((na - nb) % 12, (nb - na) % 12)
    return d == 0 or (a[-1] == b[-1] and d == 1)


def hops(Y):
    """Distances sur la carte en distances médianes au plus proche voisin (nn), et nn."""
    D = squareform(pdist(Y))
    nn = np.median(np.sort(D, axis=1)[:, 1])
    return D / nn, nn


def step_cost(H, tempo, cam):
    """Coût d'un pas (voir l'en-tête du module)."""
    rel = np.abs(np.log(tempo[:, None] / tempo[None, :]))
    tp = np.clip(rel / np.log(1.025) - 1, 0.0, TEMPO_MAX)
    codes = {c: k for k, c in enumerate(sorted(set(cam)))}
    ok = np.array([[camelot_ok(a, b) for b in codes] for a in codes])
    idx = np.array([codes[c] for c in cam])
    kp = ~ok[np.ix_(idx, idx)]
    return H + np.maximum(0.0, H - LONG) ** 2 + TEMPO_W * tp + KEY_W * kp


def cycles(H, tempo, cam, count=2, spread=0.6, restarts=8, seed=0) -> list[list[int]]:
    """`count` cycles hamiltoniens ; chacun paie `spread` de plus sur les arêtes des précédents."""
    C = step_cost(H, tempo, cam)
    P = np.zeros_like(C)
    out = []
    for k in range(count):
        t, _ = tsp.solve(C + P, restarts=restarts, seed=seed + k)
        for a, b in tsp.edges(t):
            P[a, b] += spread
            P[b, a] += spread
        # départ au morceau le plus lent, dans le sens où le tempo monte (lecture de la page)
        s = t.index(min(t, key=lambda v: tempo[v]))
        t = t[s:] + t[:s]
        if tempo[t[1:16]].mean() > tempo[t[-15:]].mean():
            t = t[:1] + t[1:][::-1]
        out.append(t)
    return out


def bottleneck_bound(H) -> float:
    """Borne inférieure du plus long pas d'un cycle : chaque arête de l'arbre couvrant minimal coupe les
    morceaux en deux groupes, et un cycle traverse cette coupe au moins deux fois."""
    T = minimum_spanning_tree(H + 1e-9 * (1 - np.eye(len(H)))).tocoo()   # deux points confondus restent reliés
    best = 0.0
    for k in range(len(T.row)):
        keep = np.arange(len(T.row)) != k
        G = csr_matrix((np.ones(keep.sum()), (T.row[keep], T.col[keep])), shape=H.shape)
        _, lab = connected_components(G, directed=False)
        A = lab == lab[T.row[k]]
        best = max(best, np.partition(H[np.ix_(A, ~A)].ravel(), 1)[1])
    return float(best)


def step_stats(tour, H, tempo, cam):
    a = np.array(tour)
    b = np.roll(a, -1)
    rel = np.abs(np.log(tempo[a] / tempo[b]))
    ok = np.array([camelot_ok(cam[x], cam[y]) for x, y in zip(a, b)])
    return H[a, b], rel, ok


def describe(tours, H, tempo, cam) -> list[dict]:
    """Nom de chaque cycle (panneau) et une ligne de mesures par cycle."""
    first = tsp.edges(tours[0])
    roads = []
    for k, t in enumerate(tours):
        h, rel, ok = step_stats(t, H, tempo, cam)
        shared = len(tsp.edges(t) & first) / len(t)
        name = f"Cycle {k + 1} · {len(t)} morceaux · pas médian {np.median(h):.1f}, max {h.max():.1f}"
        if k:
            name += f" · {shared:.0%} de pas communs avec le cycle 1"
        roads.append({"name": name, "nodes": t + t[:1]})
        print(f"  cycle {k + 1} : longueur {h.sum():.0f} nn · pas médian {np.median(h):.2f}, p95 "
              f"{np.percentile(h, 95):.2f}, max {h.max():.2f}, {(h > 3).sum()} au-delà de 3"
              f" · tempo à 2,5 % ou moins {np.mean(rel <= np.log(1.025)):.2f} · tonalités compatibles {ok.mean():.2f}"
              f" · mix long de Smart Fades (≤ 8 % et compatibles) {np.mean((rel <= np.log(1.08)) & ok):.2f}"
              + (f" · {shared:.0%} de pas communs avec le cycle 1" if k else ""))
    return roads


def route_table(df, features, Y, roads, tempo, cam) -> dict:
    """Table du suiveur : URI Music Assistant de chaque morceau (sinon son nom de fichier), carte, routes."""
    uri = {}
    if (PL / "tracks.parquet").exists():
        t = pd.read_parquet(PL / "tracks.parquet")
        uri = dict(zip(t["file"], t["uri"]))
    return {
        "playlist": CFG.playlist,
        "features": features,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tracks": [uri.get(f, f) for f in df["file"]],
        "files": df["file"].tolist(),
        "xy": np.round(Y, 3).tolist(),
        "roads": [[int(i) for i in r["nodes"]] for r in roads],
        "view": view_data(df, roads, tempo, cam),
    }


def tour_metrics(tour, tempo, cam, **spaces) -> dict:
    """Pas d'un cycle mesurés dans chaque espace donné (matrices en nn), et ce que Smart Fades en fait."""
    a = np.array(tour)
    b = np.roll(a, -1)
    rel = np.abs(np.log(tempo[a] / tempo[b]))
    ok = np.array([camelot_ok(cam[x], cam[y]) for x, y in zip(a, b)])
    out = {}
    for name, H in spaces.items():
        h = H[a, b]
        out |= {f"{name}_med": np.median(h), f"{name}_p95": np.percentile(h, 95), f"{name}_max": h.max(),
                f"{name}_gt3": int((h > 3).sum())}
    return out | {"tempo25": np.mean(rel <= np.log(1.025)), "keys": ok.mean(),
                  "long_mix": np.mean((rel <= np.log(1.08)) & ok)}


def live_cycles(files) -> list[list[int]]:
    """Cycles de la table 2D en service (data/playlists/<slug>/route_table.json), en indices de `files`."""
    p = PL / "route_table.json"
    if not p.exists():
        return []
    t = json.loads(p.read_text())
    idx = {f: k for k, f in enumerate(files)}
    if set(t["files"]) != set(idx):
        print("  table 2D en service : autres morceaux que la carte en cours, pas de comparaison")
        return []
    return [[idx[t["files"][i]] for i in r[:-1]] for r in t["roads"] if len(r) > 3 and r[0] == r[-1]]


def unit_cube(Y):
    """Centré, à l'échelle [-1, 1] sur l'axe le plus étendu (les proportions de la carte sont gardées)."""
    Y = Y - (Y.max(0) + Y.min(0)) / 2
    return Y / np.abs(Y).max()


def main_3d(df, features, Y2, tempo, cam, args):
    """Essai 3D : t-SNE 3D, cycles sur ses distances → out/<slug>/route_table_3d.json, rien d'autre."""
    from .mapping import build_features, load, reduce, tsne_xy
    full = load().set_index("file").loc[df["file"]].reset_index()   # ordre de la carte 2D
    Xp = reduce(build_features(full, features))
    Y3 = tsne_xy(Xp, dims=3)
    H, nn = hops(Y3)
    tours = cycles(H, tempo, cam, args.cycles, args.spread, args.restarts)
    print(f"{features} · {len(df)} morceaux · carte 3D · {len(tours)} cycle(s) · borne inférieure du plus long pas "
          f"{bottleneck_bound(H):.2f} nn")
    roads = describe(tours, H, tempo, cam)

    Hf, _ = hops(Xp)    # espace de départ de t-SNE (PCA 30) : la mesure commune aux deux cartes
    H2, _ = hops(Y2)
    rows = [("3D", k + 1, t) for k, t in enumerate(tours)] + [("2D", k + 1, t) for k, t in enumerate(live_cycles(df["file"]))]
    print("\n| carte | cycle | features méd / p95 / max | carte 2D méd / p95 / max | carte 3D méd / p95 / max "
          "| tempo ≤ 2,5 % | tonalités | mix long |\n|---|---|---|---|---|---|---|---|")
    for lab, k, t in rows:
        m = tour_metrics(t, tempo, cam, f=Hf, m2=H2, m3=H)
        cell = lambda p: f"{m[p + '_med']:.2f} / {m[p + '_p95']:.2f} / {m[p + '_max']:.2f}"
        print(f"| {lab} | {k} | {cell('f')} | {cell('m2')} | {cell('m3')} | {m['tempo25']:.2f} | {m['keys']:.2f} "
              f"| {m['long_mix']:.2f} |")

    table = route_table(df, features, Y2, roads, tempo, cam)
    table["xyz"] = np.round(unit_cube(Y3), 3).tolist()
    table["dims"] = 3
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "route_table_3d.json"
    cache.write_text(out, json.dumps(table, ensure_ascii=False))
    print(f"\n→ {out} (essai 3D, hors du dossier du suiveur)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sco-mix routes")
    ap.add_argument("--cycles", type=int, default=2, help="nombre de cycles (un par soirée, tiré par le suiveur)")
    ap.add_argument("--spread", type=float, default=0.6,
                    help="pénalité (en nn) sur les arêtes déjà prises par les cycles précédents")
    ap.add_argument("--restarts", type=int, default=8, help="départs de la recherche locale, par cycle")
    ap.add_argument("--dims", type=int, default=2, choices=(2, 3),
                    help="3 : essai sur une carte t-SNE 3D, écrit seulement out/<slug>/route_table_3d.json")
    args = ap.parse_args(argv)

    html = (OUT / "map.html").read_text()
    features = re.search(r'"features": "([a-z_]+)"', html).group(1)
    df = pd.read_csv(OUT / f"clusters_{features}.csv")
    Y = df[["tsne_x", "tsne_y"]].to_numpy()
    tempo = df["tempo"].to_numpy()
    # tonalité S-KEY (celle de Smart Fades, keys.py) si elle est calculée, sinon Krumhansl
    skey = "skey_camelot" in df and df["skey_camelot"].notna().all()
    cam = df["skey_camelot" if skey else "camelot"].tolist()
    if args.dims == 3:
        return main_3d(df, features, Y, tempo, cam, args)

    H, nn = hops(Y)
    tours = cycles(H, tempo, cam, args.cycles, args.spread, args.restarts)
    print(f"{features} · {len(df)} morceaux · {len(tours)} cycle(s) · borne inférieure du plus long pas "
          f"{bottleneck_bound(H):.2f} nn (tonalités {'S-KEY' if skey else 'Krumhansl'})")
    roads = describe(tours, H, tempo, cam)

    table = route_table(df, features, Y, roads, tempo, cam)
    PL.mkdir(parents=True, exist_ok=True)
    cache.write_text(PL / "route_table.json", json.dumps(table, ensure_ascii=False))

    data = {
        "features": features,
        "roads": [{"name": r["name"], "files": [df["file"].iloc[i] for i in r["nodes"]], "cycle": True,
                   "parent": None} for r in roads],
    }
    (OUT / "roads.js").write_text("window.ROADS = " + json.dumps(data, ensure_ascii=False) + ";\n")
    shutil.copy(WEB / "routes.js", OUT / "routes.js")
    print(f"→ {PL / 'route_table.json'} (suiveur), {OUT / 'roads.js'} (page)")


if __name__ == "__main__":
    main()
