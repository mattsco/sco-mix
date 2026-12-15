"""Store Smart Fades analyses computed elsewhere, the way MA's set_audio_analysis does.

Runs with Music Assistant's own code (same image), while MA itself is stopped:
MA holds library.db with locking_mode=exclusive.

usage: import_db.py DB_PATH PROVIDER_INSTANCE SRC_DIR [--only rel_path ...] [--replace] [--dry-run]
Each SRC_DIR/*.json is {"rel_path": ..., "analysis": AudioAnalysisData.to_dict()}.
Rows that already exist for smart_fades at version >= 3 are left untouched, unless --replace:
needed when the file itself changed (silence trimmed), since the old beat grid no longer fits it.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from music_assistant.controllers.streams.audio_analysis import _first_non_finite_field
from music_assistant.helpers.database import DatabaseConnection
from music_assistant.helpers.json import json_dumps
from music_assistant.models.audio_analysis import AudioAnalysisData

AA_DOMAIN = "smart_fades"
VERSION = 3


async def main() -> None:
    db_path, prov_key, src = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    rest = sys.argv[4:]
    dry = "--dry-run" in rest
    replace = "--replace" in rest
    only = set(rest[rest.index("--only") + 1 :]) - {"--dry-run", "--replace"} if "--only" in rest else None
    db = DatabaseConnection(db_path)
    await db.setup(cache_size_kib=8192, mmap_size_bytes=0)
    written = skipped = replaced = bad = 0
    try:
        for f in sorted(src.glob("*.json")):
            if f.name.startswith("._"):  # macOS AppleDouble metadata, not an analysis
                continue
            doc = json.loads(f.read_text())
            rel = doc["rel_path"]
            if only is not None and rel not in only:
                continue
            match = {"item_id": rel, "provider": prov_key, "aa_provider_domain": AA_DOMAIN,
                     "media_type": "track"}
            row = await db.get_row("audio_analysis", match)
            if row is not None and (row["analysis_version"] or 0) >= VERSION and not replace:
                skipped += 1
                continue
            analysis = AudioAnalysisData.from_dict(doc["analysis"])
            if (field := _first_non_finite_field(analysis)) is not None:
                print(f"BAD\t{rel}\tnon-finite {field}")
                bad += 1
                continue
            replaced += row is not None
            if not dry:
                await db.insert_or_replace(
                    "audio_analysis",
                    {**match, "analysis_data": json_dumps(analysis.to_dict()),
                     "analysis_version": VERSION},
                )
                await db.delete("audio_analysis_failures", match)
            written += 1
        if not dry:
            await db.commit()
        total = await db.get_count_from_query(
            f"SELECT id FROM audio_analysis WHERE aa_provider_domain = '{AA_DOMAIN}'"
        )
    finally:
        await db.close()
    print(f"written={written} replaced={replaced} skipped_existing={skipped} bad={bad} dry_run={dry} "
          f"smart_fades_rows_now={total}")


if __name__ == "__main__":
    asyncio.run(main())
