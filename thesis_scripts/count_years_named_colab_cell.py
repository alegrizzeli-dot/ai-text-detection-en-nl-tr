# Years named in the human texts of dataset v1.2. Prints numbers only; no text is shown or saved.
import collections, glob, hashlib, json, os, re, zipfile

USE_DRIVE = False                                  # False: files uploaded to this session. True: Google Drive.
WORK_DIR = "/content"
DRIVE_DIR = "/content/drive/MyDrive/thesis"        # only used when USE_DRIVE is True
NAME = "dataset_v1_2.jsonl"
EXPECTED_SHA256 = "6e520fe3b489868b1248bafbb535c1364c3e4495160af229fe4e3fce30d0d506"   # frozen on 21 Nov 2026

if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
paths = sorted(glob.glob(os.path.join(DRIVE_DIR, "**", "*"), recursive=True)) if USE_DRIVE else sorted(glob.glob(os.path.join(WORK_DIR, "*")))

data, seen = None, []
for path in paths:
    copies = []
    if os.path.basename(path) == NAME:
        copies.append((path, open(path, "rb").read()))
    elif path.lower().endswith(".zip"):
        try:
            with zipfile.ZipFile(path) as z:
                copies += [(f"{path} -> {n}", z.read(n)) for n in z.namelist() if n.replace("\\", "/").split("/")[-1] == NAME]
        except zipfile.BadZipFile:
            continue
    for where, content in copies:
        sha = hashlib.sha256(content).hexdigest()
        seen.append(f"{where} (SHA-256 {sha[:8]}...)")
        if sha == EXPECTED_SHA256 and data is None:
            data = content
            print("file:", where)
            print("SHA-256:", sha, "= the frozen dataset v1.2")
if data is None:
    raise RuntimeError("STOP: the frozen dataset_v1_2.jsonl was not found. " + ("Found instead: " + "; ".join(seen) if seen else
                       "Upload dataset_v1_2_outputs.zip in the Files pane, wait until the upload is finished, and run the cell again."))

n, with_year, years = collections.Counter(), collections.Counter(), collections.defaultdict(collections.Counter)
for line in data.split(b"\n"):
    if not line.strip():
        continue
    r = json.loads(line)
    if int(r["label"]) != 0:                       # 0 = written by a person
        continue
    found = set(re.findall(r"(?<!\d)(19[89]\d|20[0-2]\d)(?!\d)", r["text"]))   # 1980 to 2029, each year once per text
    n[r["language"]] += 1
    with_year[r["language"]] += bool(found)
    for y in found:
        years[r["language"]][y] += 1
print()
for lang in sorted(n):
    print(f"{lang}: {n[lang]} human texts, {with_year[lang]} of them name at least one year")
    print("   texts per year named:", "  ".join(f"{y}:{c}" for y, c in sorted(years[lang].items())))
