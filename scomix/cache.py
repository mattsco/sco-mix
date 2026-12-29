"""Caches d'analyse (data/*.parquet, data/*.npz) : écriture atomique, et repérage des fichiers modifiés.

**Écriture.** Un fichier est écrit à côté (`.<nom>.<pid>.tmp`), puis prend la place de l'ancien d'un seul coup :
une coupure en plein milieu laisse l'ancien intact.

**Fraîcheur.** La clé d'un morceau est son nom de fichier ; chaque ligne garde aussi la date et la taille du
fichier audio au moment de l'analyse (`stamp`). Si l'une des deux a changé, le morceau est réanalysé.

Les lignes d'avant cette version n'ont ni date ni taille. À la première lecture, elles reçoivent la date du
cache et la taille UNKNOWN : l'analyse vaut pour un fichier audio qui n'a pas bougé depuis cette date. Un
fichier plus récent est réanalysé, les autres prennent leur vraie empreinte, sans rien recalculer.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

STAMP = ["src_mtime", "src_size"]   # colonnes des .parquet ; tableau `stamps` (n, 2) des .npz
UNKNOWN = -1.0                      # taille d'une ligne d'avant les empreintes
MTIME_TOL = 2.0                     # secondes : certains partages arrondissent les dates


def write_atomic(path: Path, write):
    """`write(f)` écrit dans un fichier binaire temporaire, qui remplace ensuite `path`."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_text(path: Path, text: str):
    write_atomic(path, lambda f: f.write(text.encode()))


def write_parquet(path: Path, df: pd.DataFrame):
    write_atomic(path, df.to_parquet)


def write_npz(path: Path, **arrays):
    write_atomic(path, lambda f: np.savez(f, **arrays))


def stamp(path: Path) -> tuple[float, float]:
    st = path.stat()
    return st.st_mtime, float(st.st_size)


def review(files, stamps, written: float, tracks: list[Path]):
    """Trie un cache face aux fichiers audio de la playlist.

    `files`, `stamps` : lignes du cache (stamps à None ou NaN : ligne d'avant les empreintes) ; `written` : date du
    cache. Renvoie les lignes à garder (masque), les empreintes à jour, les morceaux à analyser, et combien
    d'entre eux l'étaient déjà mais ont changé. Un morceau hors de la playlist, ou dont le fichier est
    absent, garde sa ligne.
    """
    n = len(files)
    stamps = np.full((n, 2), np.nan) if stamps is None else np.array(stamps, float).reshape(n, 2)
    stamps[np.isnan(stamps).any(axis=1)] = (written, UNKNOWN)
    keep = np.ones(n, bool)
    row = {}
    for i, f in enumerate(files):
        if f in row:
            keep[i] = False   # deux lignes pour un même nom : la première suffit
        else:
            row[f] = i
    todo, changed = [], 0
    for p in tracks:
        i = row.get(p.name)
        if i is None:
            todo.append(p)
            continue
        mtime, size = stamp(p)
        ref, ref_size = stamps[i]
        if ref_size == UNKNOWN:
            if mtime <= ref:
                stamps[i] = mtime, size
                continue
        elif size == ref_size and abs(mtime - ref) <= MTIME_TOL:
            continue
        keep[i] = False
        todo.append(p)
        changed += 1
    return keep, stamps, todo, changed


def summary(kept: int, todo, changed: int, what: str) -> str:
    return f"{kept} déjà faits, {len(todo)} à {what}" + (f" (dont {changed} modifiés depuis)" if changed else "")


def open_table(path: Path, tracks: list[Path]):
    """Cache .parquet → (lignes encore valables, empreintes comprises ; morceaux à analyser ; dont modifiés)."""
    if not path.exists():
        return pd.DataFrame(), list(tracks), 0
    df = pd.read_parquet(path)
    if not len(df):
        return pd.DataFrame(), list(tracks), 0
    old = df[STAMP].to_numpy(float) if set(STAMP) <= set(df.columns) else None
    keep, stamps, todo, changed = review(df["file"].tolist(), old, path.stat().st_mtime, tracks)
    df = df.assign(**dict(zip(STAMP, stamps.T)))
    return df[keep].reset_index(drop=True), todo, changed


def open_npz(path: Path, tracks: list[Path], columns: tuple[str, ...]):
    """Cache .npz → ({"files": […], "stamps": […], colonne: […]}, morceaux à analyser, dont modifiés)."""
    names = ("files", "stamps", *columns)
    if not path.exists():
        return {k: [] for k in names}, list(tracks), 0
    with np.load(path, allow_pickle=True) as z:
        data = {k: z[k] for k in z.files}
    files = data["files"].tolist()
    keep, stamps, todo, changed = review(files, data.get("stamps"), path.stat().st_mtime, tracks)
    data["stamps"] = stamps
    return {k: list(data[k][keep]) for k in names}, todo, changed
