#!/usr/bin/env python3
"""Check figures/ and web/ against figures/manifest.json and the \\dualfigure calls in chapters/ and appendices/.

Usage: python3 scripts/check_figures.py [REPO_DIR]

Fails (exit 1) if a manifest id lacks a static file (pdf, png, and svg where listed) or
its web asset. A chapter call with no manifest entry is reported only (chapter rows may
still be running); it is not a failure.
"""
import json
import re
import sys
from pathlib import Path

REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
manifest = json.loads((REPO / "figures" / "manifest.json").read_text(encoding="utf-8"))

missing = []
for fid, e in sorted(manifest.items()):
    paths = [e["static"]["pdf"], e["static"]["png"]]
    if e["static"].get("svg"):
        paths.append(e["static"]["svg"])
    if e.get("web"):
        paths.append(e["web"])
    for rel in paths:
        if not (REPO / rel).is_file():
            missing.append("%s: missing %s" % (fid, rel))

calls = {}
for tex in sorted((REPO / "chapters").glob("*.tex")) + sorted((REPO / "appendices").glob("*.tex")):
    txt = re.sub(r"(?m)^\s*%.*$", "", tex.read_text(encoding="utf-8"))
    for m in re.finditer(r"\\(?:dualfigure|dualfigureunnumbered|duallab)\{([^}]+)\}", txt):
        calls.setdefault(m.group(1), []).append(tex.relative_to(REPO).as_posix())

no_entry = sorted(i for i in calls if i not in manifest)
hangul = sorted(fid for fid, e in manifest.items() if re.search(r"[\uac00-\ud7a3]", e["caption"]))

print("manifest ids: %d" % len(manifest))
print("ids with every listed file present: %d" % (len(manifest) - len({m.split(":")[0] for m in missing})))
print("macro calls in chapters/ and appendices/: %d distinct ids" % len(calls))
print("calls with no manifest entry (report only): %s" % (", ".join(no_entry) if no_entry else "none"))
print("captions containing Hangul: %s" % (", ".join(hangul) if hangul else "none"))
if missing:
    print("MISSING FILES:")
    for line in missing:
        print("  " + line)
    print("RESULT: FAIL")
    sys.exit(1)
print("RESULT: PASS (no manifest id without files)")
