"""usage: check_durations.py OUT_DIR 'LIST_GLOB'

Compare each analysis' decoded duration with the file's real duration (ffprobe)."""
import json, glob, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
out_dir, listing = sys.argv[1], sys.argv[2]
local = {}
for f in glob.glob(listing):
    for line in open(f):
        r, l = json.loads(line); local[r] = l
def dur(path):
    o = subprocess.run(["ffprobe","-v","error","-show_entries","format=duration","-of","csv=p=0",path],
                       capture_output=True,text=True,stdin=subprocess.DEVNULL).stdout.strip()
    return float(o)
files = glob.glob(out_dir+"/*.json")
import hashlib
def one(f):
    d = json.load(open(f)); r = d["rel_path"]
    if r not in local or not f.endswith(hashlib.sha1(r.encode()).hexdigest()+".json"):
        return f, r, None, None
    return f, r, d["analysis"]["duration"], dur(local[r])
bad = 0
with ThreadPoolExecutor(8) as ex:
    for f, r, a, real in ex.map(one, files):
        if a is None:
            bad += 1; print("UNKNOWN", f, r[:80]); continue
        if abs(a - real) > 1.0 and a < 1799:
            bad += 1; print("TRUNC", f, round(a,1), round(real,1))
print("checked", len(files), "truncated", bad)
