"""Run Music Assistant 2.10.15's own Smart Fades analysis on local files.

Feeds the provider exactly what MA's background scan feeds it: the file decoded by
ffmpeg at its native rate and channel count, as PCM in the container bit depth MA
picks (16 -> s16, 24 -> s24, else s32), in 1-second chunks.

usage: analyze.py OUT_DIR  (reads JSON ["rel_path", "local_path"] lines on stdin)
Writes OUT_DIR/<sha1(rel_path)>.json = {"rel_path", "analysis": AudioAnalysisData.to_dict()}.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

from music_assistant_models.enums import ContentType, MediaType
from music_assistant_models.media_items import AudioFormat

from music_assistant.providers.smart_fades.provider import SmartFadesProvider

log = logging.getLogger("sf")


def probe(path: str) -> tuple[int, int, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=sample_rate,channels,bits_per_raw_sample,bits_per_sample,sample_fmt",
         "-of", "json", path],
        capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL,
    ).stdout
    s = json.loads(out)["streams"][0]
    bits = int(s.get("bits_per_raw_sample") or 0) or int(s.get("bits_per_sample") or 0)
    if not bits:
        bits = {"s16": 16, "s16p": 16, "s32": 32, "s32p": 32}.get(s.get("sample_fmt", ""), 16)
    return int(s["sample_rate"]), int(s["channels"]), bits


def make_provider() -> SmartFadesProvider:
    import os

    import torch

    torch.set_num_threads(int(os.environ.get("SF_THREADS", "2")))
    prov = object.__new__(SmartFadesProvider)
    prov._data = {}
    prov._device = "cpu"
    prov._models = None
    prov.logger = log

    class _AA:
        @staticmethod
        def playback_active() -> bool:
            return False

    class _Mass:
        class streams:  # noqa: N801
            audio_analysis = _AA

    prov.mass = _Mass  # type: ignore[assignment]

    async def run_inline(func, /, *args, **kwargs):  # noqa: ANN001, ANN202
        return await asyncio.to_thread(func, *args, **kwargs)

    prov._run_offloaded = run_inline  # type: ignore[method-assign]
    prov._models = prov._initialize_models()
    return prov


class _SD:
    """The few StreamDetails fields _start_analysis reads."""

    def __init__(self, item_id: str) -> None:
        self.item_id = item_id
        self.provider = "local"
        self.media_type = MediaType.TRACK


async def analyze(prov: SmartFadesProvider, rel_path: str, local_path: str) -> dict:
    rate, channels, bits = probe(local_path)
    container = bits if bits in (16, 24) else 32
    ctype = ContentType.from_bit_depth(bits)
    fmt = AudioFormat(content_type=ctype, sample_rate=rate, bit_depth=container, channels=channels)
    ff_fmt = {16: "s16le", 24: "s24le", 32: "s32le"}[container]
    sid = hashlib.sha1(rel_path.encode()).hexdigest()
    ok = await prov._start_analysis(sid, _SD(rel_path), fmt)
    assert ok
    chunk = rate * channels * container // 8
    proc = subprocess.Popen(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", local_path, "-f", ff_fmt, "-ac", str(channels),
         "-ar", str(rate), "-"],
        stdout=subprocess.PIPE, stdin=subprocess.DEVNULL,
    )
    assert proc.stdout is not None
    while True:
        buf = proc.stdout.read(chunk)
        if not buf:
            break
        await prov.process_pcm_chunk(sid, buf)
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg exit {proc.returncode}")
    analysis = await prov._finalize(sid)
    if analysis is None:
        raise RuntimeError("no analysis")
    real = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
         local_path], capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL,
    ).stdout.strip())
    if abs(analysis.duration - min(real, prov.max_analysis_duration)) > 1.0:
        raise RuntimeError(f"decoded {analysis.duration:.1f}s of {real:.1f}s")
    return analysis.to_dict()


async def main() -> None:
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    prov = make_provider()
    for line in sys.stdin:
        rel_path, local_path = json.loads(line)
        dest = out_dir / (hashlib.sha1(rel_path.encode()).hexdigest() + ".json")
        if dest.exists():
            continue
        t0 = time.time()
        try:
            data = await analyze(prov, rel_path, local_path)
        except Exception as err:  # noqa: BLE001
            print(f"FAIL\t{rel_path}\t{err}", flush=True)
            continue
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps({"rel_path": rel_path, "analysis": data}))
        tmp.rename(dest)
        print(f"OK\t{time.time() - t0:.1f}s\t{rel_path}", flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    asyncio.run(main())
