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
Les FLAC sont réencodés en FLAC (sans perte) ; les MP3 et AAC sont coupés à la trame près, sans réencodage
(OGG et Opus : à la page près, il peut rester jusqu'à une seconde de silence de plus au début).
Tags et pochette sont recopiés du fichier d'origine. Chaque fichier modifié est d'abord copié dans --backup, sans
jamais y écraser une copie différente (elle est alors numérotée : « titre (2).mp3 »).

Rien n'est coupé sur la foi du seul rapport : les silences de chaque fichier à corriger sont mesurés de nouveau, donc
reprendre deux fois le même --report ne coupe qu'une fois. Le fichier corrigé est relu avant de prendre la place de
l'original ; s'il a perdu du son, si son .m4a existe déjà ou si une étape échoue, l'original reste tel quel, les autres
fichiers sont traités, et la commande finit en erreur avec la liste des fichiers laissés de côté.

Le volume n'est pas touché : Music Assistant normalise lui-même la sonie à la lecture (réglage « volume
normalization » de chaque lecteur), sans abîmer les fichiers. L'audit signale seulement les écarts forts et les
crêtes au-dessus de 0 dBTP.

Après un nettoyage, les analyses Smart Fades des fichiers modifiés sont à refaire (la fin, voire le début, a bougé).
"""
import concurrent.futures as cf
import csv
import filecmp
import json
import os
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
SOUND_TOL = 0.5         # écart de durée du son (hors silences) admis entre l'original et le fichier corrigé, en s
MP4_EXTS = {".m4a", ".mp4"}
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


def silences(x, sr):
    """(niveaux par bloc, pas, blocs audibles, silence au début, silence à la fin) ; silences à None si rien ne s'entend"""
    db, hop = frames_db(x, sr)
    loud = np.where(db > SIL_DB)[0]
    if len(loud) == 0:
        return db, hop, loud, None, None
    return db, hop, loud, round(loud[0] * hop, 2), round(len(x) / sr - (loud[-1] + 1) * hop, 2)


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
    db, hop, loud, head, tail = silences(x, sr0)
    if head is None:
        r["problems"].append("entièrement silencieux")
        return r
    r["head_silence"], r["tail_silence"] = head, tail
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
    if codec == "aac" and Path(r["file"]).suffix.lower() not in MP4_EXTS:
        acts.append("remux .m4a")
    if (r.get("head_silence") or 0) > HEAD_MAX:
        acts.append(f"début -{r['head_silence'] - HEAD_KEEP:.1f} s")
    if (r.get("tail_silence") or 0) > TAIL_MAX:
        acts.append(f"fin -{r['tail_silence'] - TAIL_KEEP:.1f} s")
    if codec == "flac" and (r.get("sample_rate") or 44100) > 48000:
        acts.append("44,1 kHz")
    return acts


def measure(path):
    """ce que plan_fix et fix_one ont besoin de savoir, lu dans le fichier tel qu'il est maintenant. La durée est celle
    du son décodé : celle de ffprobe n'est qu'une estimation pour un MP3 sans en-tête VBR ou de l'AAC brut."""
    pr = probe(path)
    a = next((s for s in pr.get("streams", []) if s.get("codec_type") == "audio"), None)
    if a is None:
        raise RuntimeError("aucune piste audio lisible")
    sr = int(a.get("sample_rate", 44100))
    x, err = decode(path, sr)
    if len(x) == 0:
        raise RuntimeError("décodage vide" + (f" ({err.splitlines()[0]})" if err else ""))
    head, tail = silences(x, sr)[3:]
    return dict(file=Path(path).name, container=pr["format"]["format_name"], codec=a.get("codec_name"), sample_rate=sr,
                bits=a.get("bits_per_raw_sample") or a.get("bits_per_sample"), duration=len(x) / sr,
                head_silence=head, tail_silence=tail)


def open_tags(path, container):
    """le fichier vu par mutagen, d'après le conteneur que ffprobe a reconnu : l'extension peut être fausse"""
    import mutagen
    from mutagen.id3 import ID3, ID3NoHeaderError
    from mutagen.mp4 import MP4
    if "mp4" in container.split(","):
        return MP4(path)
    if container in ("mp3", "aac"):   # flux brut : les tags sont un bloc ID3 posé devant
        try:
            return ID3(path)
        except ID3NoHeaderError:
            return ID3()
    f = mutagen.File(path)
    if f is None:
        raise RuntimeError(f"tags illisibles ({container})")
    return f


def copy_tags(src, src_container, dst, dst_container):
    """recopie tags et pochette. ffmpeg a déjà passé ce qu'il sait traduire (voir fix_one) ; ceci remet le reste."""
    from mutagen.flac import FLAC
    from mutagen.id3 import ID3
    from mutagen.mp4 import MP4, MP4Cover
    a, b = open_tags(src, src_container), open_tags(dst, dst_container)
    if isinstance(a, ID3):
        if isinstance(b, ID3):
            if a:
                a.save(dst, v2_version=3)
        elif isinstance(b, MP4):   # AAC brut qui était dans un .mp3 : ffmpeg a traduit les textes, pas la pochette
            pics = [p for p in a.getall("APIC") if p.mime in ("image/jpeg", "image/jpg", "image/png")]
            if pics:
                kind = MP4Cover.FORMAT_PNG if pics[0].mime == "image/png" else MP4Cover.FORMAT_JPEG
                b["covr"] = [MP4Cover(pics[0].data, kind)]
                b.save()
        else:
            raise RuntimeError(f"tags {src_container} → {dst_container} : pas prévu")
        return
    if type(a) is not type(b):
        raise RuntimeError(f"tags {src_container} → {dst_container} : pas prévu")
    if isinstance(a, FLAC):
        b.delete()
        b.clear_pictures()
        for p in a.pictures:
            b.add_picture(p)
    if a.tags:
        if b.tags is None:
            b.add_tags()
        if isinstance(a.tags, ID3):   # WAV, AIFF
            for f in a.tags.values():
                b.tags.add(f)
        else:
            for k in set(a.tags.keys()):
                b[k] = a[k]
    b.save()


def keep_original(path, backup):
    """copie le fichier dans backup sans jamais y écraser autre chose ; une copie identique déjà là suffit"""
    backup.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        dst = backup / (path.name if n == 1 else f"{path.stem} ({n}){path.suffix}")
        try:
            f = open(dst, "xb")
        except FileExistsError:
            if filecmp.cmp(path, dst, shallow=False):
                return dst
            n += 1
            continue
        with f, open(path, "rb") as g:
            shutil.copyfileobj(g, f)
        shutil.copystat(path, dst)
        return dst


def put_in_place(tmp, path, out):
    """met tmp à la place de path, sous le nom out, d'un seul coup : une coupure laisse l'ancien fichier ou le nouveau"""
    staged = path.with_name(f".{path.name}.sco-mix-tmp")   # même disque ; nom caché, que Music Assistant ne lit pas
    reserved = False
    try:
        shutil.copyfile(tmp, staged)
        if out != path:
            open(out, "x").close()   # échoue si le nom est pris, même par un autre fichier de ce même nettoyage
            reserved = True
        os.replace(staged, out)
        reserved = False
        if out != path:
            path.unlink()
    finally:
        staged.unlink(missing_ok=True)
        if reserved:
            out.unlink()


def fix_one(path, backup, apply):
    """corrige un fichier d'après ce qu'il contient maintenant, pas d'après le rapport ; lève une erreur, sans y avoir
    touché, si ce n'est pas possible sans risque"""
    path = Path(path)
    r = measure(path)
    acts = plan_fix(r)
    remux = "remux .m4a" in acts
    out = path.with_suffix(".m4a") if remux else path
    if remux and out.exists():
        raise RuntimeError(f"{out.name} existe déjà, à départager à la main")
    if not acts or not apply:
        return acts, out.name
    sr0, codec, container = r["sample_rate"], r["codec"], r["container"]
    head, tail = r["head_silence"] or 0.0, r["tail_silence"] or 0.0
    start = head - HEAD_KEEP if head > HEAD_MAX else 0.0
    end = r["duration"] - (tail - TAIL_KEEP) if tail > TAIL_MAX else None
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / ("x" + out.suffix)
        cmd = ["ffmpeg", "-v", "error", "-y"]
        if start:
            cmd += ["-ss", f"{start:.3f}"]
        cmd += ["-i", str(path)]
        if end:
            cmd += ["-t", f"{end - start:.3f}"]
        # WAV et AIFF ont des tags que mutagen ne lit pas (LIST INFO…), et ffmpeg sait traduire ID3 → MP4
        cmd += ["-map", "0:a:0", "-map_metadata", "0" if container in ("wav", "aiff", "aac", "mp3") else "-1"]
        if codec == "flac":
            cmd += ["-c:a", "flac"]
            if sr0 > 48000:
                cmd += ["-af", "aresample=44100:resampler=soxr:precision=28", "-sample_fmt", "s32" if (r.get("bits") or "16") == "24" else "s16"]
            elif str(r.get("bits")) == "24":
                cmd += ["-sample_fmt", "s32"]
        else:
            cmd += ["-c:a", "copy"]
        p = subprocess.run(cmd + [str(tmp)], capture_output=True, text=True, errors="replace")
        if p.returncode:
            raise RuntimeError("ffmpeg : " + (p.stderr.strip().splitlines() or ["échec"])[0])
        copy_tags(path, container, tmp, probe(tmp)["format"]["format_name"])
        new = measure(tmp)
        sound = lambda m: m["duration"] - (m["head_silence"] or 0) - (m["tail_silence"] or 0)
        if abs(sound(new) - sound(r)) > SOUND_TOL:
            raise RuntimeError(f"le son passerait de {sound(r):.1f} à {sound(new):.1f} s")
        keep_original(path, backup)
        try:
            put_in_place(tmp, path, out)
        except FileExistsError:
            raise RuntimeError(f"{out.name} existe déjà, à départager à la main") from None
    return acts, out.name


def main(argv):
    if len(argv) < 2 or argv[0] not in ("audit", "clean"):
        print(__doc__)
        return
    cmd, folder = argv[0], Path(argv[1]).expanduser()
    opt = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d
    jobs = int(opt("--jobs", 6))
    out = Path(opt("--out", Path("out/tracks") / (folder.name + ".csv")))
    rep = opt("--report")
    backup = Path(opt("--backup", folder.parent / f"{folder.name} (originaux avant nettoyage)")).expanduser()
    if cmd == "clean" and backup.exists() and backup.samefile(folder):
        sys.exit("--backup doit être un autre dossier que celui de la musique")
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
    todo = [(folder / r["file"], r) for r in res if plan_fix(r)]
    print(f"\n{len(todo)} fichiers à corriger" + ("" if apply else " (simulation : ajouter --apply)"))
    done, failed = [], []
    with cf.ProcessPoolExecutor(jobs) as ex:
        futs = {ex.submit(fix_one, p, backup, apply): p.name for p, _ in todo}
        for f in cf.as_completed(futs):
            name = futs[f]
            try:
                acts, new = f.result()
            except Exception as e:
                failed.append(name)
                print(f"  {name[:70]:70} LAISSÉ TEL QUEL : {e}", flush=True)
                continue
            if acts:
                done.append((name, new))
            print(f"  {name[:70]:70} {', '.join(acts) or 'rien à faire, a changé depuis le rapport'}"
                  + (f"  → {new}" if new != name else ""), flush=True)
    if apply and done:
        print(f"\noriginaux copiés dans : {backup}")
        with cf.ProcessPoolExecutor(jobs) as ex:
            res2 = list(ex.map(audit_one, [folder / new for _, new in done]))
        left = [(r["file"], [p for p in r["problems"] if "silence au" in p or "échantillonnage" in p or "extension" in p]) for r in res2]
        left = [x for x in left if x[1]]
        print("contrôle après correction :", "rien à redire" if not left else left)
    if failed:
        print(f"\n{len(failed)} fichier(s) laissé(s) tel(s) quel(s) : " + ", ".join(sorted(failed)))
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
