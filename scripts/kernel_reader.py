"""Connect each kernel chapter to complete source files and a call-order walkthrough."""
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
BOOK = "https://github.com/ita9naiwa/modern-gpu-programming/blob/main/"
FA4 = ("https://github.com/Dao-AILab/flash-attention/blob/"
       "a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/")


def attach_reader(body, meta):
    slug = meta["slug"]
    guide = json.loads((ROOT / "kernels" / (slug + ".json")).read_text(encoding="utf-8"))
    files = {Path(f).stem: {"local": f, "url": BOOK + f} for f in meta["files"]}
    if slug == "fa4":
        for name in guide["upstream"]:
            if name in files:
                raise ValueError(f"Duplicate upstream and local file in {slug}: {name}")
            files[name] = {"url": FA4 + name + ".py"}
    limits = {Path(f).stem: len((ROOT / f).read_bytes().splitlines()) for f in meta["files"]}
    for name, first, last, section, title, note in guide["steps"]:
        if (name not in files or not 1 <= first <= last <= limits.get(name, last)
                or f'id="{section}"' not in body or not title or not note):
            raise ValueError(f"Bad reading step in {slug}: {name}:{first}-{last} ({section})")
    # Links in the prose remain normal permalinks without scripting. Reject
    # missing files and out-of-bounds references before publishing a new build.
    for url, line in re.findall(r'href="(https://github.com/[^"]+?\.py)#L(\d+)', body):
        if url.startswith(BOOK + "labs/"):
            key = Path(url).stem
            if files.get(key, {}).get("url") != url or not 1 <= int(line) <= limits[key]:
                raise ValueError(f"Unmapped source link in {slug}: {url}#L{line}")
    downloads = " ".join(
        f'<a class="lab-file" href="web/listings/{f}.txt" download="{Path(f).name}">{Path(f).name}</a>'
        for f in meta["files"])
    if set(files) != {step[0] for step in guide["steps"]}:
        raise ValueError(f"Every source file in {slug} needs a reading step")
    data = json.dumps({"files": files, "steps": guide["steps"]}, ensure_ascii=False).replace("<", r"\u003c")
    origin = ""
    if slug == "fa4":
        origin = ('<span>Only the optional upstream steps need GitHub. We use the '
                  '<a href="https://pypi.org/project/flash-attn-4/4.0.0b44/">4.0.0b44 source revision</a>. '
                  'The driver and teaching kernel are available offline.</span>')
    reader = (
        f'<div class="code-guide" id="{slug}-code">'
        '<div class="guide-heading"><strong>Read the implementation</strong>'
        f'<a href="#{guide["steps"][0][3]}">Go to the explanation &darr;</a></div>'
        '<div class="guide-mount"></div>'
        f'<p class="guide-files">Full lab files {downloads}{origin}</p>'
        f'<script type="application/json" class="guide-data">{data}</script></div>'
    )
    head = re.search(r'<div class="chapterlead">.*?</div>', body, re.S)
    if not head:
        raise ValueError(f"Missing chapter lead for {slug}")
    return body[:head.end()] + reader + body[head.end():]
