"""Configuration : sco-mix.toml dans le dossier courant (ou SCOMIX_CONFIG)."""
import os
import re
import tomllib
import unicodedata
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    root: Path
    data_dir: Path              # cache d'analyse audio, partagé par toutes les playlists
    out_dir: Path               # pages de la playlist en cours (out/<slug>)
    playlist_dir: Path          # données de la playlist en cours (data/playlists/<slug>)
    ma_url: str                 # WebSocket de Music Assistant, ex. ws://192.168.1.10:8095/ws
    ma_token_file: Path | None  # jeton longue durée de Music Assistant (jamais dans le repo)
    playlist: str               # playlist en cours (sco-mix -p "Nom", sinon la première de `playlists`)
    playlists: list[str]        # toutes les playlists cartographiées
    audio_root: Path | None     # dossier local où le chemin d'un morceau du fournisseur fichiers existe aussi
    audio_dir: Path | None      # sans Music Assistant : dossier de fichiers audio à analyser
    features: str               # espace de la carte de la playlist en cours : dj, combined_effnet, effnet,
                                # handcrafted, clap, combined (`features`, ou `features_by_playlist`)
    ha_ssh: str              # ssh de la machine Home Assistant, ex. root@192.168.1.10
    ha_share: str            # dossier de l'add-on sur cette machine, vu depuis ssh

    @property
    def ma_token(self) -> str:
        env = os.environ.get("MA_TOKEN")
        if env:
            return env.strip()
        if self.ma_token_file and self.ma_token_file.exists():
            return self.ma_token_file.read_text().strip()
        raise SystemExit("Jeton Music Assistant introuvable : MA_TOKEN ou ma_token_file dans sco-mix.toml.")


def slug(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-") or "playlist"


def _path(v):
    return Path(os.path.expanduser(v)) if v else None


def load() -> Config:
    path = Path(os.environ.get("SCOMIX_CONFIG", "sco-mix.toml")).resolve()
    raw = tomllib.loads(path.read_text()) if path.exists() else {}
    root = path.parent
    playlists = raw.get("playlists") or ([raw["playlist"]] if raw.get("playlist") else [])
    playlist = os.environ.get("SCOMIX_PLAYLIST") or (playlists[0] if playlists else "")
    data_dir = root / raw.get("data_dir", "data")
    return Config(
        root=root,
        data_dir=data_dir,
        out_dir=root / raw.get("out_dir", "out") / slug(playlist),
        playlist_dir=data_dir / "playlists" / slug(playlist),
        ma_url=raw.get("ma_url", "ws://homeassistant.local:8095/ws"),
        ma_token_file=_path(raw.get("ma_token_file")),
        playlist=playlist,
        playlists=playlists,
        audio_root=_path(raw.get("audio_root")),
        audio_dir=_path(raw.get("audio_dir")),
        features=raw.get("features_by_playlist", {}).get(playlist, raw.get("features", "dj")),
        ha_ssh=raw.get("ha_ssh", raw.get("green_ssh", "")),
        ha_share=raw.get("ha_share", raw.get("green_share", "/share/sco-mix")),
    )


CFG = load()
