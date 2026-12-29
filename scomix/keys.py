"""Tonalité vue par Smart Fades : S-KEY (Deezer), plus un deuxième avis Essentia EDMA.

Smart Fades (Music Assistant 2.10) ne fait un mix long que si les deux tonalités sont compatibles sur
la roue Camelot, et il les lit avec **S-KEY** (Deezer, ICASSP 2025 ; code MIT, poids repris tels quels
par Music Assistant). La tonalité Krumhansl de `features.py` ne s'accorde avec S-KEY que pour un
morceau sur deux sur la playlist de test : pour que deux voisins de la carte fassent un mix long, il
faut la tonalité de S-KEY.

- **S-KEY** : VQT (nnAudio) puis ChromaNet, sur les trois fenêtres de 30 s de l'analyse (Music
  Assistant écoute tout le morceau). Sortie : la tonalité et les 24 probabilités.
- **EDMA** : `KeyExtractor(profileType="edma")` d'Essentia, profils appris sur de la musique
  électronique. Ne sert pas à la carte : c'est le contrôle indépendant de `sco-mix eval`, pour vérifier
  qu'un espace qui suit S-KEY rapproche des tonalités vraiment compatibles, pas seulement
  « compatibles selon S-KEY ».

Le réseau ci-dessous reprend `music_assistant/providers/smart_fades/resources/skey_model.py`
(lui-même repris de https://github.com/deezer/skey, licence MIT), réduit à l'inférence. Les poids
(skey.pt, 750 Ko) sont téléchargés au premier lancement depuis le tag 2.10.15 de Music Assistant :
ce sont exactement ceux du Smart Fades installé.

Sortie : data/keys.parquet. Reprend là où il s'est arrêté, et refait les morceaux dont le fichier
a changé (voir cache.py).
"""
import math
import shutil
import sys
import urllib.request
import warnings

import numpy as np
import pandas as pd

from . import cache
from .common import DATA, ROOT, list_tracks, load_windows, read_tags
from .features import CAMELOT_MAJ, CAMELOT_MIN, NOTES

SKEY_URL = ("https://raw.githubusercontent.com/music-assistant/server/2.10.15/"
            "music_assistant/providers/smart_fades/resources/skey.pt")
SKEY_PT = ROOT / "models" / "skey.pt"
SR = 22050          # S-KEY
SR_EDMA = 44100     # KeyExtractor
FLAT = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}
# sortie de ChromaNet : 12 majeures depuis La, puis 12 mineures depuis Si
SKEY_KEYS = ["A Major", "Bb Major", "B Major", "C Major", "C# Major", "D Major", "D# Major", "E Major",
             "F Major", "F# Major", "G Major", "G# Major", "B minor", "C minor", "C# minor", "D minor",
             "D# minor", "E minor", "F minor", "F# minor", "G minor", "G# minor", "A minor", "Bb minor"]


def camelot(note: str, minor: bool) -> str:
    t = NOTES.index(FLAT.get(note, note))
    return (CAMELOT_MIN if minor else CAMELOT_MAJ)[t]


SKEY_CAMELOT = [camelot(k.split()[0], k.endswith("minor")) for k in SKEY_KEYS]


# ------------------------------------------------------------------ S-KEY (inférence seulement)
def _skey_modules():
    import torch
    from nnAudio.features.vqt import VQT as _VQT
    from torch import nn

    class ConvNeXtBlock(nn.Module):
        def __init__(self, ch, kernel):
            super().__init__()
            self.dwconv = nn.Conv2d(ch, ch, kernel_size=kernel, padding=kernel // 2, groups=ch,
                                    padding_mode="replicate")
            self.pwconv1 = nn.Linear(ch, 4 * ch)
            self.act = nn.GELU()
            self.pwconv2 = nn.Linear(4 * ch, ch)
            self.gamma = nn.Parameter(torch.ones(ch))

        def forward(self, x):
            y = self.dwconv(x)
            y = nn.functional.layer_norm(y, y.shape[1:]).permute(0, 2, 3, 1)
            y = self.gamma * self.pwconv2(self.act(self.pwconv1(y)))
            return x + y.permute(0, 3, 1, 2)

    class TimeDownsamplingBlock(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.conv = nn.Conv2d(cin, cout, kernel_size=(1, 2), stride=(1, 2))
            self.act = nn.GELU()

        def forward(self, x):
            return self.act(self.conv(nn.functional.layer_norm(x, x.shape[1:])))

    class ChromaNet(nn.Module):
        def __init__(self, channels=(2, 3, 40, 40, 30, 10, 3), kernels=(7, 7, 7, 7, 7, 5, 5)):
            super().__init__()
            cin, down, conv = 1, [], []
            for c, k in zip(channels, kernels):
                down.append(TimeDownsamplingBlock(cin, c))
                conv.append(ConvNeXtBlock(c, k))
                cin = c
            self.time_downsampling_blocks = nn.ModuleList(down)
            self.convnext_blocks = nn.ModuleList(conv)
            self.global_average_pool = nn.AdaptiveAvgPool2d((12, 1))
            self.classifier = nn.Conv2d(cin, 2, kernel_size=(1, 1))
            self.batch_norm = nn.BatchNorm2d(2, affine=False)

        def forward(self, x):
            for d, c in zip(self.time_downsampling_blocks, self.convnext_blocks):
                x = c(d(x))
            b, ch, f, t = x.shape   # moyenne des octaves → chromagramme
            x = x.reshape(b, ch, f // 12, 12, t).mean(dim=2)
            x = self.batch_norm(self.classifier(self.global_average_pool(x)))
            return torch.softmax(x.flatten(1), dim=-1)

    class VQT(_VQT):
        def forward(self, x):
            v = super().forward(x, "Magnitude", "librosa")[:, None]        # (B, 1, 99, T)
            db = 10.0 * torch.log10(torch.clamp(v, min=1e-10))
            db = torch.maximum(db, db.amax(dim=(-3, -2, -1), keepdim=True) - 80.0)
            return db / 80.0 + 1.0

    return torch, VQT, ChromaNet


def load_skey():
    if not SKEY_PT.exists():
        SKEY_PT.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(SKEY_URL) as r:
            cache.write_atomic(SKEY_PT, lambda f: shutil.copyfileobj(r, f))
    torch, VQT, ChromaNet = _skey_modules()
    stone = torch.load(SKEY_PT, map_location="cpu", weights_only=False)["stone"]
    vqt = VQT(fmin=27.5, n_bins=99, bins_per_octave=12, verbose=False)
    net = ChromaNet()
    vqt.load_state_dict({k.removeprefix("hcqt."): v for k, v in stone.items() if "hcqt" in k})
    net.load_state_dict({k.removeprefix("chromanet."): v for k, v in stone.items() if "chromanet" in k})
    vqt.eval()
    net.eval()

    def predict(windows):
        with torch.inference_mode():
            # VQT de chaque fenêtre, 84 bandes du bas (comme CropCQT sans transposition), mises bout à bout
            blocks = [vqt(torch.from_numpy(np.ascontiguousarray(w, np.float32))[None, None])[:, :, :84] for w in windows]
            return net(torch.cat(blocks, -1))[0].numpy()

    return predict


# ------------------------------------------------------------------ passe audio
def edma(y):
    import essentia
    import essentia.standard as es
    essentia.log.warningActive = False
    key, scale, strength = es.KeyExtractor(profileType="edma", sampleRate=SR_EDMA)(essentia.array(y))
    return camelot(key, scale == "minor"), float(strength)


def analyse(path, predict):
    warnings.filterwarnings("ignore")
    stamp = cache.stamp(path)
    duration = read_tags(path)["duration"]
    p = predict(load_windows(path, SR, duration))
    k = int(p.argmax())
    e_cam, e_strength = edma(np.concatenate(load_windows(path, SR_EDMA, duration)).astype(np.float32))
    return {"file": path.name, "skey": SKEY_KEYS[k], "skey_camelot": SKEY_CAMELOT[k], "skey_p": float(p[k]),
            **{f"skey_p{i}": float(v) for i, v in enumerate(p)},
            "edma_camelot": e_cam, "edma_strength": e_strength, **dict(zip(cache.STAMP, stamp))}


def main(limit: int | None = None):
    out = DATA / "keys.parquet"
    done, todo, changed = cache.open_table(out, list_tracks())
    todo = todo[:limit]
    print(cache.summary(len(done), todo, changed, "analyser (S-KEY + EDMA)"), flush=True)
    if "file" in done:
        cache.write_parquet(out, done)   # empreintes à jour, et plus de ligne périmée même si la suite échoue
    if not todo:
        return
    predict = load_skey()
    rows = []
    for i, path in enumerate(todo, 1):
        try:
            rows.append(analyse(path, predict))
        except Exception as e:  # un fichier illisible ne doit pas tout arrêter
            print("ERREUR", path.name, repr(e), flush=True)
        if i % 50 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)}", flush=True)
            cache.write_parquet(out, pd.concat([done, pd.DataFrame(rows)], ignore_index=True))
    print(f"→ {out} : {len(done) + len(rows)} morceaux")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
