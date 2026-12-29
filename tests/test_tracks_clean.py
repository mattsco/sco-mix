"""`sco-mix tracks clean` sur de vrais petits fichiers fabriqués par ffmpeg : aucun ne doit perdre de musique,
ni d'original, ni de tags.

    uv run python -m unittest discover tests
"""
import contextlib
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import mutagen
from mutagen.flac import FLAC, Picture
from mutagen.id3 import APIC, ID3, TALB, TCON, TIT2, TPE1
from mutagen.mp4 import MP4, MP4Cover
from PIL import Image

from scomix import tracks

HEAD, SOUND, TAIL = 4.0, 6.0, 8.0


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def make(path, *codec, head=HEAD, sound=SOUND, tail=TAIL, freq=440, rate=44100):
    """silence, son, silence : la forme de morceau que clean raccourcit"""
    ffmpeg("-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate={rate}:duration={sound}",
           "-af", f"adelay={int(head * 1000)}:all=1,apad=pad_dur={tail}", "-ac", "2", *codec, path)
    return path


def shape(path):
    """(silence au début, son, silence à la fin), mesurés sur le fichier décodé"""
    x, _ = tracks.decode(path, 44100)
    db, hop = tracks.frames_db(x, 44100)
    loud = [i for i, v in enumerate(db) if v > tracks.SIL_DB]
    return loud[0] * hop, (loud[-1] + 1 - loud[0]) * hop, len(x) / 44100 - (loud[-1] + 1) * hop


def jpeg():
    b = io.BytesIO()
    Image.new("RGB", (400, 400), "red").save(b, "JPEG")
    return b.getvalue()


class Clean(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.music, self.backup = self.root / "musique", self.root / "originaux"
        self.music.mkdir()
        self.report = self.root / "audit.csv"

    def run_tracks(self, *args):
        """lance la commande ; rend (sortie, code de fin)"""
        out, code = io.StringIO(), 0
        with contextlib.redirect_stdout(out):
            try:
                tracks.main([args[0], str(self.music), "--jobs", "2", *map(str, args[1:])])
            except SystemExit as e:
                code = e.code or 0
        return out.getvalue(), code

    def audit(self):
        self.run_tracks("audit", "--out", self.report)

    def clean(self, *extra):
        return self.run_tracks("clean", "--report", self.report, "--backup", self.backup, "--apply", *extra)

    def assertTrimmed(self, path, sound=SOUND):
        h, s, t = shape(path)
        self.assertAlmostEqual(s, sound, delta=0.25, msg=f"{path.name} : la musique a été coupée")
        self.assertLess(h, 1.4 if path.suffix in (".ogg", ".opus") else 0.6)   # Ogg : coupé à la page près
        self.assertLess(t, 1.4)

    # --- relancer, écraser ---

    def test_same_report_twice_changes_nothing_more(self):
        codecs = {"a.flac": ["-c:a", "flac"], "b.mp3": ["-b:a", "192k"], "c.m4a": ["-c:a", "aac"], "d.wav": [],
                  "e.ogg": ["-c:a", "libvorbis"], "f.opus": ["-c:a", "libopus"], "g.aiff": []}
        for name, codec in codecs.items():
            make(self.music / name, *codec)
        originals = {n: (self.music / n).read_bytes() for n in codecs}
        self.audit()
        self.assertEqual(self.clean()[1], 0)
        after = {n: (self.music / n).read_bytes() for n in codecs}
        for n in codecs:
            self.assertTrimmed(self.music / n)
        self.assertEqual(self.clean()[1], 0)
        for n in codecs:
            self.assertEqual((self.music / n).read_bytes(), after[n], f"{n} recoupé")
            self.assertEqual((self.backup / n).read_bytes(), originals[n], f"original de {n} écrasé")

    def test_backup_of_another_version_is_kept(self):
        make(self.music / "a.flac")
        self.audit()
        self.backup.mkdir()
        (self.backup / "a.flac").write_bytes(b"original d'un nettoyage precedent")
        now = (self.music / "a.flac").read_bytes()
        self.clean()
        self.assertEqual((self.backup / "a.flac").read_bytes(), b"original d'un nettoyage precedent")
        self.assertIn(now, [p.read_bytes() for p in self.backup.iterdir()])

    def test_backup_in_the_music_folder_is_refused(self):
        f = make(self.music / "a.flac")
        before = f.read_bytes()
        self.audit()
        _, code = self.run_tracks("clean", "--report", self.report, "--backup", self.music, "--apply")
        self.assertTrue(code)
        self.assertEqual(f.read_bytes(), before)
        self.assertEqual([p.name for p in self.music.iterdir()], ["a.flac"])

    def test_simulation_writes_nothing(self):
        f = make(self.music / "a.flac")
        before = f.read_bytes()
        self.audit()
        out, _ = self.run_tracks("clean", "--report", self.report, "--backup", self.backup)
        self.assertIn("a.flac", out)
        self.assertEqual(f.read_bytes(), before)
        self.assertFalse(self.backup.exists())

    # --- AAC mal nommé ---

    def aac_as_mp3(self, name, **kw):
        m4a = make(self.root / "x.m4a", "-c:a", "aac", **kw)
        return Path(shutil.move(m4a, self.music / name))

    def test_existing_m4a_is_not_overwritten(self):
        mp3 = self.aac_as_mp3("a.mp3", head=0, tail=0)
        other = make(self.music / "a.m4a", "-c:a", "aac", head=0, tail=0, freq=880)
        fine = make(self.music / "b.flac")
        before = mp3.read_bytes(), other.read_bytes()
        self.audit()
        out, code = self.clean()
        self.assertEqual((mp3.read_bytes(), other.read_bytes()), before)
        self.assertIn("a.m4a existe déjà", out)
        self.assertTrue(code)
        self.assertTrimmed(fine)

    def test_two_files_wanting_the_same_m4a(self):
        self.aac_as_mp3("a.mp3", head=0, tail=0)
        make(self.music / "a.aac", "-c:a", "aac", head=0, tail=0, freq=880)
        self.audit()
        self.clean()
        left = sorted(p.name for p in self.music.iterdir())
        self.assertEqual(len(left), 2, left)
        self.assertIn("a.m4a", left)

    def test_mp4_named_mp3_keeps_every_tag(self):
        f = self.aac_as_mp3("a.mp3")
        m = MP4(f)
        m["\xa9nam"], m["\xa9ART"], m["\xa9gen"] = "Titre", ["Un", "Deux"], "House"
        m["covr"] = [MP4Cover(jpeg())]
        m.save()
        self.audit()
        self.assertEqual(self.clean()[1], 0)
        self.assertFalse(f.exists())
        new = MP4(self.music / "a.m4a")
        self.assertEqual((new["\xa9nam"], new["\xa9ART"], new["\xa9gen"]), (["Titre"], ["Un", "Deux"], ["House"]))
        self.assertEqual(bytes(new["covr"][0]), jpeg())
        self.assertTrimmed(self.music / "a.m4a")

    def test_raw_aac_named_mp3(self):
        raw = make(self.root / "x.aac", "-c:a", "aac")
        for name, tagged in (("nu.mp3", False), ("tags.mp3", True)):
            shutil.copy(raw, self.music / name)
            if tagged:
                self.id3(ID3()).save(self.music / name)
        fine = make(self.music / "z.flac")
        self.audit()
        out, code = self.clean()
        self.assertEqual(code, 0, out)
        for name in ("nu.m4a", "tags.m4a"):
            self.assertTrimmed(self.music / name)
        new = MP4(self.music / "tags.m4a")
        self.assertEqual((new["\xa9nam"], new["\xa9ART"], new["\xa9alb"], new["\xa9gen"]),
                         (["Titre"], ["Artiste"], ["Album"], ["House"]))
        self.assertEqual(bytes(new["covr"][0]), jpeg())
        self.assertTrimmed(fine)

    # --- tags ---

    @staticmethod
    def id3(t):
        for f in (TIT2(3, "Titre"), TPE1(3, "Artiste"), TALB(3, "Album"), TCON(3, "House"),
                  APIC(3, "image/jpeg", 3, "", jpeg())):
            t.add(f)
        return t

    def test_tags_and_cover_survive(self):
        pic = Picture()
        pic.data, pic.mime, pic.type = jpeg(), "image/jpeg", 3
        for name, codec in {"a.flac": [], "b.ogg": ["-c:a", "libvorbis"], "c.opus": ["-c:a", "libopus"]}.items():
            f = mutagen.File(make(self.music / name, *codec))
            f["title"], f["artist"], f["genre"] = "Titre", ["Un", "Deux"], "House"
            if name == "a.flac":
                f.add_picture(pic)
            else:
                import base64
                f["metadata_block_picture"] = base64.b64encode(pic.write()).decode()
            f.save()
        for name in ("d.wav", "e.aiff", "f.mp3"):
            f = mutagen.File(make(self.music / name))
            if f.tags is None:
                f.add_tags()
            self.id3(f.tags)
            f.save()
        make(self.music / "g.wav", "-metadata", "title=Titre", "-metadata", "artist=Artiste")  # LIST INFO, sans ID3
        before = {p.name: mutagen.File(p).tags for p in self.music.iterdir()}
        self.audit()
        self.assertEqual(self.clean()[1], 0)
        for name in ("a.flac", "b.ogg", "c.opus"):
            f = mutagen.File(self.music / name)
            for k in ("title", "artist", "genre", "metadata_block_picture"):
                self.assertEqual(f.get(k), before[name].get(k), f"{name} : {k}")
            self.assertTrimmed(self.music / name)
        self.assertEqual(FLAC(self.music / "a.flac").pictures[0].data, jpeg())
        for name in ("d.wav", "e.aiff", "f.mp3"):
            t = mutagen.File(self.music / name).tags
            self.assertIsNotNone(t, name)
            for k in ("TIT2", "TPE1", "TALB", "TCON"):
                self.assertEqual(t[k].text, before[name][k].text, f"{name} : {k}")
            self.assertEqual(t.getall("APIC")[0].data, jpeg())
        info = tracks.probe(self.music / "g.wav")["format"]["tags"]
        self.assertEqual((info["title"], info["artist"]), ("Titre", "Artiste"))

    # --- fichiers qui posent problème ---

    def test_vbr_without_header_is_not_cut_short(self):
        """durée estimée par ffprobe fausse : seule la durée décodée compte"""
        for name, head in (("a.mp3", 0), ("b.mp3", 10)):
            make(self.music / name, "-q:a", "2", "-write_xing", "0", head=head, sound=20, tail=20)
        self.audit()
        self.assertEqual(self.clean()[1], 0)
        for name in ("a.mp3", "b.mp3"):
            self.assertTrimmed(self.music / name, sound=20)

    def test_raw_mp3_named_m4a_is_left_alone(self):
        """ffmpeg refuse du MP3 dans un .m4a : rien à faire sans renommer, donc on n'y touche pas"""
        f = Path(shutil.move(make(self.root / "x.mp3"), self.music / "a.m4a"))
        before = f.read_bytes()
        self.audit()
        out, code = self.clean()
        self.assertTrue(code)
        self.assertIn("LAISSÉ TEL QUEL", out)
        self.assertEqual(f.read_bytes(), before)
        self.assertEqual([p.name for p in self.music.iterdir()], ["a.m4a"])

    def test_one_bad_file_does_not_stop_the_others(self):
        bad, good = make(self.music / "a.flac"), make(self.music / "b.flac")
        self.audit()
        bad.write_bytes(b"plus du tout un flac")
        out, code = self.clean()
        self.assertTrue(code)
        self.assertIn("a.flac", out)
        self.assertEqual(bad.read_bytes(), b"plus du tout un flac")
        self.assertTrimmed(good)

    def test_high_rate_flac(self):
        f = make(self.music / "a.flac", "-sample_fmt", "s32", rate=96000)
        self.audit()
        self.assertEqual(self.clean()[1], 0)
        self.assertEqual(FLAC(f).info.sample_rate, 44100)
        self.assertTrimmed(f)

    def test_nothing_left_behind(self):
        make(self.music / "a.flac")
        self.audit()
        self.clean()
        self.assertEqual([p.name for p in self.music.iterdir()], ["a.flac"])


if __name__ == "__main__":
    unittest.main()
