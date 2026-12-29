"""Lit une playlist de Music Assistant → data/playlists/<slug>/tracks.parquet.

Pour chaque morceau : son URI Music Assistant (clé du suiveur), son chemin chez le
fournisseur « fichiers » et le chemin local correspondant sous `audio_root`.
"""
from pathlib import Path

import pandas as pd

from . import cache
from .common import PL
from .config import CFG
from .ma import MusicAssistant


def find_playlist(ma, name):
    items = ma.call("music/playlists/library_items", search=name, limit=50)
    exact = [p for p in items if p["name"] == name]
    if not exact:
        names = ", ".join(sorted(p["name"] for p in items)) or "aucune"
        raise SystemExit(f"Playlist « {name} » introuvable (trouvées : {names}).")
    return exact[0]


def main(argv=None):
    if not CFG.playlist:
        raise SystemExit("Indique `playlists` dans sco-mix.toml, ou sco-mix -p \"Nom de la playlist\".")
    with MusicAssistant(CFG.ma_url, CFG.ma_token) as ma:
        pl = find_playlist(ma, CFG.playlist)
        tracks = ma.call("music/playlists/playlist_tracks", item_id=str(pl["item_id"]),
                         provider_instance_id_or_domain=pl["provider"])
    rows = []
    for t in tracks:
        maps = t.get("provider_mappings") or []
        fs = next((m for m in maps if m.get("provider_domain", "").startswith("filesystem")), None)
        rel = fs["item_id"] if fs else (t["item_id"] if t["provider"].startswith("filesystem") else "")
        local = CFG.audio_root / rel if (CFG.audio_root and rel) else None
        rows.append({
            "file": Path(rel).name if rel else "",
            "uri": t["uri"],
            "rel_path": rel,
            "local_path": str(local) if local and local.exists() else "",
            "title": t["name"] + (f" ({t['version']})" if t.get("version") else ""),
            "artist": ";".join(a["name"] for a in t.get("artists") or []),
            "duration": t.get("duration") or 0,
            "position": t.get("position"),
        })
    df = pd.DataFrame(rows)
    PL.mkdir(parents=True, exist_ok=True)
    cache.write_parquet(PL / "tracks.parquet", df)
    dup = df["file"][df["file"].duplicated() & (df["file"] != "")]
    missing = (df["local_path"] == "").sum()
    print(f"« {pl['name']} » : {len(df)} morceaux, {len(df) - missing} retrouvés sous {CFG.audio_root}")
    if missing:
        print(f"  {missing} sans fichier local : ni analysés ni cartographiés")
    if len(dup):
        print(f"  attention : {len(dup)} noms de fichier en double, un seul sera analysé")
