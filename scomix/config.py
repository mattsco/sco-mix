"""Configuration : sco-mix.toml dans le dossier courant (ou SCOMIX_CONFIG)."""
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    root: Path
    data_dir: Path
    out_dir: Path
    ma_url: str                 # WebSocket de Music Assistant, ex. ws://192.168.1.10:8095/ws
    ma_token_file: Path | None  # jeton longue durée de Music Assistant (jamais dans le repo)
    playlist: str               # nom de la playlist Music Assistant à cartographier
    audio_root: Path | None     # dossier local où le chemin d'un morceau du fournisseur fichiers existe aussi
    audio_dir: Path | None      # sans Music Assistant : dossier de fichiers audio à analyser
    features: str               # espace de la carte : combined_effnet, effnet, handcrafted, clap, combined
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


def _path(v):
    return Path(os.path.expanduser(v)) if v else None


def load() -> Config:
    path = Path(os.environ.get("SCOMIX_CONFIG", "sco-mix.toml")).resolve()
    raw = tomllib.loads(path.read_text()) if path.exists() else {}
    root = path.parent
    return Config(
        root=root,
        data_dir=root / raw.get("data_dir", "data"),
        out_dir=root / raw.get("out_dir", "out"),
        ma_url=raw.get("ma_url", "ws://homeassistant.local:8095/ws"),
        ma_token_file=_path(raw.get("ma_token_file")),
        playlist=raw.get("playlist", ""),
        audio_root=_path(raw.get("audio_root")),
        audio_dir=_path(raw.get("audio_dir")),
        features=raw.get("features", "combined_effnet"),
        ha_ssh=raw.get("ha_ssh", ""),
        ha_share=raw.get("ha_share", "/share/sco-mix"),
    )


CFG = load()
