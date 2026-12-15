"""Contrôle et nettoyage des fichiers audio d'un dossier de musique.

    sco-mix tracks audit <dossier> [--jobs 6] [--out rapport.csv]
    sco-mix tracks clean <dossier> [--apply] [--backup <dossier>] [--jobs 6] [--report <audit.csv>]

`audit` ne modifie rien. Il décode chaque fichier en entier et mesure :
  - erreurs de décodage (fichier tronqué ou abîmé) ;
  - silence au début, à la fin, et trous de silence au milieu ;
  - sonie (EBU R128 : intégrée en LUFS, plage LRA, crête vraie en dBTP), écart à la médiane du dossier ;
  - écrêtage (suites d'échantillons collés à 0 dBFS), décalage continu (DC) ;
  - stéréo : faux stéréo (deux canaux identiques), canal muet, canaux en opposition de phase, déséquilibre ;
  - coupure haute du spectre : un FLAC coupé sous 17,5 kHz vient d'un MP3, un MP3 coupé à 16 kHz est un ancien 128 kb/s ;
  - fréquence d'échantillonnage hors 44,1/48 kHz (le mode flux de Music Assistant redémarre en boucle sur du 96 kHz) ;
  - durée anormale, tags manquants (titre, artiste), pochette absente ou petite, extension qui ne correspond pas au codec ;
  - doublons probables (même titre et mêmes artistes une fois normalisés).

`clean` corrige ce qui se corrige sans perte de qualité, et seulement avec --apply (sans, il dit ce qu'il ferait) :
  - silence de fin de plus de 3 s : ramené à 1 s ; silence de début de plus de 2 s : ramené à 0,3 s ;
  - plus de 48 kHz : rééchantillonné en 44,1 kHz (FLAC seulement) ;
  - extension fausse (de l'AAC dans un .mp3) : remuxé en .m4a sans réencodage.
Les FLAC sont réencodés en FLAC (sans perte) ; les MP3 et AAC sont coupés à la trame près, sans réencodage.
Tags et pochette sont recopiés du fichier d'origine. Chaque fichier modifié est d'abord copié dans --backup.

Le volume n'est pas touché : Music Assistant normalise lui-même la sonie à la lecture (réglage « volume
normalization » de chaque lecteur), sans abîmer les fichiers. L'audit signale seulement les écarts forts et les
crêtes au-dessus de 0 dBTP.

Après un nettoyage, les analyses Smart Fades des fichiers modifiés sont à refaire (la fin, voire le début, a bougé).
"""
import concurrent.futures as cf
import csv
import json
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

import numpy as np

EXTS = {".flac", ".mp3", ".m4a", ".mp4", ".aac", ".wav", ".ogg", ".opus", ".aiff", ".aif"}
SIL_DB = -60.0          # en dessous : silence (dBFS, RMS sur 50 ms)
TAIL_MAX, TAIL_KEEP = 3.0, 1.0
HEAD_MAX, HEAD_KEEP = 2.0, 0.3
GAP_MIN = 8.0           # trou de silence au milieu du morceau
LOUD_DEV = 4.0          # écart à la médiane du dossier, en LU
CLIP_PCT = 0.5          # part d'échantillons écrêtés (3 de suite à pleine échelle) au-delà de laquelle on le signale
FAKE_LOSSLESS_HZ = 17500  # FLAC coupé plus bas : vient d'un MP3/AAC (entre 17,5 et 19 kHz, certains masters le sont aussi)
TP_MAX = 2.0            # crête vraie signalée au-delà (dBTP) ; les fichiers compressés dépassent souvent 0
CODEC_EXT = {"flac": ".flac", "mp3": ".mp3", "aac": ".m4a", "alac": ".m4a", "vorbis": ".ogg", "opus": ".opus"}


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(path)],
                         capture_output=True, text=True).stdout
    return json.loads(out or "{}")


def loudness(path):
    """EBU R128 par ffmpeg : sonie intégrée, plage de sonie, crête vraie"""
    err = subprocess.run(["ffmpeg", "-nostats", "-hide_banner", "-i", str(path), "-map", "0:a:0",
                          "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
    summ = err[err.rfind("Summary:"):]
    get = lambda pat: (float(m.group(1)) if (m := re.search(pat, summ)) else None)
    return dict(lufs=get(r"I:\s+(-?[\d.]+) LUFS"), lra=get(r"LRA:\s+(-?[\d.]+) LU"), true_peak=get(r"Peak:\s+(-?[\d.]+) dBFS"))


def decode(path, sr):
    """audio en float32 stéréo, et les erreurs de décodage"""
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "2", "-ar", str(sr),
                        "-f", "f32le", "-"], capture_output=True)
    x = np.frombuffer(p.stdout, dtype=np.float32).reshape(-1, 2)
    return x, p.stderr.decode(errors="replace").strip()


def frames_db(x, sr, hop=0.05):
    n = int(sr * hop)
    m = len(x) // n
    if m == 0:
        return np.array([-120.0]), hop
    rms = np.sqrt(np.mean(x[: m * n].reshape(m, n, 2) ** 2, axis=(1, 2)) + 1e-12)
    return 20 * np.log10(rms), hop


def cutoff_hz(x, sr):
    """fréquence où le spectre s'effondre : un MP3/AAC coupe net (−50 à −90 dB) vers 15–20 kHz, un sans-perte non.
    Spectre moyen sur ~150 fenêtres, médiane par bande de 250 Hz (les pics isolés ne comptent pas),
    comparé au niveau médian 1–5 kHz ; coupure = haut de la dernière bande à moins de 45 dB sous ce niveau."""
    mono = x.mean(axis=1)
    n = 8192
    if len(mono) < n * 4:
        return None
    starts = np.linspace(len(mono) * 0.1, len(mono) * 0.9 - n, 150).astype(int)
    win = np.hanning(n)
    spec = np.mean([np.abs(np.fft.rfft(mono[s:s + n] * win)) ** 2 for s in starts], axis=0)
    db = 10 * np.log10(spec + 1e-20)
    f = np.fft.rfftfreq(n, 1 / sr)
    ref = np.median(db[(f > 1000) & (f < 5000)])
    cut = None
    for lo in np.arange(5000, min(sr / 2, 22050) - 250, 250):
        band = db[(f >= lo) & (f < lo + 250)]
        if len(band) and np.median(band) - ref > -45:
            cut = lo + 250
    return float(cut) if cut else None


def norm_key(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return " ".join(sorted(set(re.sub(r"[^a-z0-9]+", " ", s).split()) - {"original", "mix", "the", "feat", "ft"}))


def tags_of(path):
    import mutagen
    try:
        a = mutagen.File(path, easy=True) or {}
    except Exception:
        return {}, 0
    t = {k: (a.get(k) or [""])[0] for k in ("title", "artist", "album")}
    pic = 0
    try:
        full = mutagen.File(path)
        if path.suffix.lower() == ".flac":
            pics = full.pictures
            pic = max((p.width or 1 for p in pics), default=0) if pics else 0
            if pics and not pics[0].width:
                pic = _img_side(pics[0].data)
        elif path.suffix.lower() == ".mp3":
            ap = full.tags.getall("APIC") if full.tags else []
            pic = _img_side(ap[0].data) if ap else 0
        elif path.suffix.lower() in (".m4a", ".mp4"):
            cv = (full.tags or {}).get("covr")
            pic = _img_side(bytes(cv[0])) if cv else 0
    except Exception:
        pass
    return t, pic


def _img_side(data):
    try:
        from PIL import Image
        import io
        return min(Image.open(io.BytesIO(data)).size)
    except Exception:
        return 1  # présente, taille inconnue


def audit_one(path):
    path = Path(path)
    r = dict(file=path.name, problems=[])
    pr = probe(path)
    a = next((s for s in pr.get("streams", []) if s.get("codec_type") == "audio"), None)
    if a is None:
        r["problems"].append("aucune piste audio")
        return r
    sr0 = int(a.get("sample_rate", 44100))
    r.update(codec=a.get("codec_name"), sample_rate=sr0, bits=a.get("bits_per_raw_sample") or a.get("bits_per_sample"),
             channels=a.get("channels"), bitrate=int(float(pr["format"].get("bit_rate", 0))) // 1000,
             duration=round(float(pr["format"].get("duration", 0)), 1))
    exp = CODEC_EXT.get(r["codec"])
    if exp and path.suffix.lower() != exp and not (exp == ".m4a" and path.suffix.lower() == ".mp4"):
        r["problems"].append(f"extension {path.suffix} mais codec {r['codec']}")
    if sr0 not in (44100, 48000):
        r["problems"].append(f"échantillonnage {sr0} Hz")
    x, err = decode(path, sr0)
    if err:
        r["decode_errors"] = err[:300]
        r["problems"].append("erreurs de décodage")
    if len(x) == 0:
        r["problems"].append("décodage vide")
        return r
    dur = len(x) / sr0
    db, hop = frames_db(x, sr0)
    loud = np.where(db > SIL_DB)[0]
    if len(loud) == 0:
        r["problems"].append("entièrement silencieux")
        return r
    r["head_silence"] = round(loud[0] * hop, 2)
    r["tail_silence"] = round(dur - (loud[-1] + 1) * hop, 2)
    if r["head_silence"] > HEAD_MAX:
        r["problems"].append(f"silence au début {r['head_silence']:.1f} s")
    if r["tail_silence"] > TAIL_MAX:
        r["problems"].append(f"silence à la fin {r['tail_silence']:.1f} s")
    quiet = db[loud[0]: loud[-1] + 1] <= SIL_DB
    gaps, run = [], 0
    for i, q in enumerate(quiet):
        run = run + 1 if q else 0
        if run == int(round(GAP_MIN / hop)):
            gaps.append(round((loud[0] + i) * hop - GAP_MIN, 1))
    if gaps:
        r["problems"].append(f"trou de silence de plus de {GAP_MIN:.0f} s à {', '.join(f'{g:.0f} s' for g in gaps[:3])}")
    # écrêtage : au moins 3 échantillons de suite à pleine échelle
    full = np.abs(x) >= 0.999
    clip = int(np.sum(full[2:] & full[1:-1] & full[:-2]))
    r["clipped_pct"] = round(100 * clip / full.size, 3)
    if r["clipped_pct"] > CLIP_PCT:
        r["problems"].append(f"écrêtage ({r['clipped_pct']:.2f} % des échantillons)")
    dc = np.abs(x.mean(axis=0))
    if dc.max() > 0.01:
        r["problems"].append(f"décalage continu {dc.max():.3f}")
    # stéréo
    rmsl, rmsr = np.sqrt(np.mean(x[:, 0] ** 2)), np.sqrt(np.mean(x[:, 1] ** 2))
    if (r.get("channels") or 2) >= 2:
        if min(rmsl, rmsr) < 1e-4 and max(rmsl, rmsr) > 1e-3:
            r["problems"].append("un canal muet")
        else:
            bal = 20 * np.log10((rmsl + 1e-12) / (rmsr + 1e-12))
            corr = float(np.corrcoef(x[::4, 0], x[::4, 1])[0, 1])
            r["stereo_corr"], r["balance_db"] = round(corr, 3), round(float(bal), 1)
            if np.max(np.abs(x[:, 0] - x[:, 1])) < 1e-4:
                r["problems"].append("faux stéréo (deux canaux identiques)")
            elif corr < -0.3:
                r["problems"].append(f"canaux en opposition de phase (corrélation {corr:.2f})")
            if abs(bal) > 3:
                r["problems"].append(f"déséquilibre gauche/droite {bal:+.1f} dB")
    c = cutoff_hz(x, sr0)
    r["cutoff_khz"] = round(c / 1000, 1) if c else None
    if c:
        lossless = r["codec"] in ("flac", "alac", "pcm_s16le", "pcm_s24le")
        if lossless and c < FAKE_LOSSLESS_HZ:
            r["problems"].append(f"faux sans-perte : spectre coupé à {c / 1000:.1f} kHz")
        elif not lossless and c < 16500:
            r["problems"].append(f"qualité basse : spectre coupé à {c / 1000:.1f} kHz")
    del x
    r.update(loudness(path))
    if r.get("true_peak") is not None and r["true_peak"] > TP_MAX:
        r["problems"].append(f"crête vraie {r['true_peak']:+.1f} dBTP")
    if dur < 90:
        r["problems"].append(f"très court ({dur:.0f} s)")
    elif dur > 20 * 60:
        r["problems"].append(f"très long ({dur / 60:.0f} min)")
    t, pic = tags_of(path)
    r.update(title=t.get("title", ""), artist=t.get("artist", ""), cover_px=pic)
    if not t.get("title") or not t.get("artist"):
        r["problems"].append("tags titre/artiste manquants")
    if not pic:
        r["problems"].append("pas de pochette")
    elif 1 < pic < 300:
        r["problems"].append(f"pochette petite ({pic} px)")
    return r


def files_in(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXTS and not p.name.startswith("."))


def run_audit(folder, jobs=6, quiet=False):
    files = files_in(folder)
    res = []
    with cf.ProcessPoolExecutor(jobs) as ex:
        for i, r in enumerate(ex.map(audit_one, files, chunksize=2), 1):
            res.append(r)
            if not quiet and (i % 25 == 0 or i == len(files)):
                print(f"  {i}/{len(files)}", flush=True)
    vals = [r["lufs"] for r in res if r.get("lufs") is not None]
    med = statistics.median(vals) if vals else None
    for r in res:
        if med is not None and r.get("lufs") is not None:
            r["lufs_dev"] = round(r["lufs"] - med, 1)
            if abs(r["lufs_dev"]) > LOUD_DEV:
                r["problems"].append(f"volume {r['lufs_dev']:+.1f} LU par rapport à la médiane ({med:.1f} LUFS)")
    groups = {}
    for r in res:
        k = norm_key(f"{r.get('artist', '')} {r.get('title', '')}") if r.get("title") else None
        if k:
            groups.setdefault(k, []).append(r)
    for g in groups.values():
        if len(g) > 1:
            for r in g:
                r["problems"].append("doublon probable : " + " / ".join(o["file"] for o in g if o is not r))
    return res, med


def write_report(res, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["file", "problems", "codec", "sample_rate", "bitrate", "duration", "head_silence", "tail_silence", "lufs",
            "lufs_dev", "lra", "true_peak", "clipped_pct", "stereo_corr", "balance_db", "cutoff_khz", "cover_px",
            "title", "artist", "decode_errors"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in res:
            w.writerow({**r, "problems": " ; ".join(r["problems"])})
    json.dump(res, open(out.with_suffix(".json"), "w"), ensure_ascii=False, indent=1)


def summary(res, med):
    from collections import Counter
    kinds = Counter(re.sub(r"[\d.,+\-]+.*$|:.*$|\(.*$", "", p).strip() for r in res for p in r["problems"])
    print(f"{len(res)} fichiers, {sum(1 for r in res if r['problems'])} avec au moins une remarque"
          + (f" ; sonie médiane {med:.1f} LUFS" if med is not None else ""))
    for k, n in kinds.most_common():
        print(f"  {n:4}  {k}")


# --- nettoyage ---------------------------------------------------------------------------------------------------

def plan_fix(r):
    """ce que clean ferait pour ce fichier : liste d'actions"""
    acts = []
    codec = r.get("codec")
    if r.get("problems") and any(p.startswith("extension") for p in r["problems"]) and codec == "aac":
        acts.append("remux .m4a")
    if (r.get("head_silence") or 0) > HEAD_MAX:
        acts.append(f"début -{r['head_silence'] - HEAD_KEEP:.1f} s")
    if (r.get("tail_silence") or 0) > TAIL_MAX:
        acts.append(f"fin -{r['tail_silence'] - TAIL_KEEP:.1f} s")
    if codec == "flac" and (r.get("sample_rate") or 44100) > 48000:
        acts.append("44,1 kHz")
    return acts


def copy_tags(src, dst):
    import mutagen
    from mutagen.flac import FLAC
    from mutagen.id3 import ID3
    from mutagen.mp4 import MP4
    s, d = src.suffix.lower(), dst.suffix.lower()
    if s == ".flac" and d == ".flac":
        a, b = FLAC(src), FLAC(dst)
        b.delete(); b.clear_pictures()
        for k, v in a.tags.items() if a.tags else []:
            b[k] = v
        for p in a.pictures:
            b.add_picture(p)
        b.save()
    elif s == ".mp3" and d == ".mp3":
        try:
            ID3(src).save(dst, v2_version=3)
        except mutagen.id3.ID3NoHeaderError:
            pass
    elif d in (".m4a", ".mp4"):
        if s in (".m4a", ".mp4"):
            a, b = MP4(src), MP4(dst)
            for k, v in (a.tags or {}).items():
                b[k] = v
            b.save()
        else:  # AAC qui était dans un .mp3 : tags ID3 → MP4
            ea, b = mutagen.File(src, easy=True) or {}, MP4(dst)
            for k, atom in (("title", "\xa9nam"), ("artist", "\xa9ART"), ("album", "\xa9alb"), ("date", "\xa9day")):
                if ea.get(k):
                    b[atom] = ea[k][0]
            b.save()


def fix_one(path, r, backup, apply):
    path = Path(path)
    acts = plan_fix(r)
    if not acts or not apply:
        return path.name, acts, None
    sr0 = r.get("sample_rate") or 44100
    dur = r["duration"]
    start = max(0.0, r["head_silence"] - HEAD_KEEP) if r.get("head_silence", 0) > HEAD_MAX else 0.0
    end = dur - (r["tail_silence"] - TAIL_KEEP) if r.get("tail_silence", 0) > TAIL_MAX else None
    codec = r["codec"]
    newext = ".m4a" if codec == "aac" else path.suffix.lower()
    out = path.with_suffix(newext)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / ("x" + newext)
        cmd = ["ffmpeg", "-v", "error", "-y"]
        if start:
            cmd += ["-ss", f"{start:.3f}"]
        cmd += ["-i", str(path)]
        if end:
            cmd += ["-t", f"{end - start:.3f}"]
        cmd += ["-map", "0:a:0", "-map_metadata", "-1"]
        if codec == "flac":
            cmd += ["-c:a", "flac"]
            if sr0 > 48000:
                cmd += ["-af", "aresample=44100:resampler=soxr:precision=28", "-sample_fmt", "s32" if (r.get("bits") or "16") == "24" else "s16"]
            elif str(r.get("bits")) == "24":
                cmd += ["-sample_fmt", "s32"]
        else:
            cmd += ["-c:a", "copy"]
        cmd += [str(tmp)]
        subprocess.run(cmd, check=True)
        copy_tags(path, tmp)
        backup.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup / path.name)
        if out != path:
            path.unlink()
        shutil.move(tmp, out)
    return path.name, acts, out.name


def main(argv):
    if len(argv) < 2 or argv[0] not in ("audit", "clean"):
        print(__doc__)
        return
    cmd, folder = argv[0], Path(argv[1]).expanduser()
    opt = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d
    jobs = int(opt("--jobs", 6))
    out = Path(opt("--out", Path("out/tracks") / (folder.name + ".csv")))
    rep = opt("--report")
    if rep:   # repartir d'un audit déjà fait (son .json) au lieu de tout redécoder
        res = json.load(open(Path(rep).with_suffix(".json")))
        res = [r for r in res if (folder / r["file"]).exists()]
        med = None
        print(f"audit repris de {rep} ({len(res)} fichiers)")
    else:
        print(f"audit de {folder} ({len(files_in(folder))} fichiers)…", flush=True)
        res, med = run_audit(folder, jobs)
        write_report(res, out)
        summary(res, med)
        print(f"rapport : {out} (+ .json)")
    if cmd == "audit":
        return
    apply = "--apply" in argv
    backup = Path(opt("--backup", folder.parent / f"{folder.name} (originaux avant nettoyage)")).expanduser()
    todo = [(folder / r["file"], r) for r in res if plan_fix(r)]
    print(f"\n{len(todo)} fichiers à corriger" + ("" if apply else " (simulation : ajouter --apply)"))
    done = []
    with cf.ProcessPoolExecutor(jobs) as ex:
        futs = [ex.submit(fix_one, p, r, backup, apply) for p, r in todo]
        for f in cf.as_completed(futs):
            name, acts, new = f.result()
            done.append((name, acts, new))
            print(f"  {name[:70]:70} {', '.join(acts)}" + (f"  → {new}" if new and new != name else ""), flush=True)
    if apply and done:
        print(f"\noriginaux copiés dans : {backup}")
        with cf.ProcessPoolExecutor(jobs) as ex:
            res2 = list(ex.map(audit_one, [folder / (new or name) for name, _, new in done]))
        left = [(r["file"], [p for p in r["problems"] if "silence au" in p or "échantillonnage" in p or "extension" in p]) for r in res2]
        left = [x for x in left if x[1]]
        print("contrôle après correction :", "rien à redire" if not left else left)


if __name__ == "__main__":
    main(sys.argv[1:])
