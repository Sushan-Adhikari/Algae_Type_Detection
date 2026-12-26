"""Asks the model about 200 photos from iNaturalist that it was not trained on.

    python evaluation/evaluate.py            # downloads the photos (about 20 MB) first

photos.json has the number, species and photographer of every photo. People on iNaturalist identified the species.
"""
import json
import pathlib
import time
import urllib.request

import torch
from ultralytics import YOLO

HERE = pathlib.Path(__file__).parent
KINDS = ["blue-green-algae", "brown-algae", "red-algae"]
LIMIT = 0.25  # the usual setting of YOLO


def main():
    photos, folder = json.loads((HERE / "photos.json").read_text()), HERE / "data"
    folder.mkdir(exist_ok=True)
    for p in photos:
        path = folder / f"{p['photo']}.jpg"
        if not path.exists():
            request = urllib.request.Request(p["url"], headers={"User-Agent": "model-evaluation/1.0"})
            path.write_bytes(urllib.request.urlopen(request, timeout=60).read())
            time.sleep(0.3)
    model = YOLO(HERE.parent / "best_yolov8m_model.pt")
    device = "mps" if torch.backends.mps.is_available() else 0 if torch.cuda.is_available() else "cpu"
    table = {k: {"photos": 0, **{a: 0 for a in KINDS}, "nothing": 0} for k in KINDS + ["none"]}
    each = []
    for p in photos:
        r = model.predict(folder / f"{p['photo']}.jpg", conf=0.01, iou=0.5, device=device, verbose=False)[0]
        best = {k: 0.0 for k in KINDS}
        for c, s in zip(r.boxes.cls, r.boxes.conf):
            best[model.names[int(c)]] = max(best[model.names[int(c)]], float(s))
        answer = max(best, key=best.get)
        answer = answer if best[answer] >= LIMIT else "nothing"
        table[p["kind"]]["photos"] += 1
        table[p["kind"]][answer] += 1
        each.append({"photo": p["photo"], "is": p["kind"], "answer": answer, **{k: round(v, 3) for k, v in best.items()}})
    result = {"limit": LIMIT, "rows: what is in the photo, columns: the surest answer": table}
    print(json.dumps(result, indent=1))
    (HERE / "results.json").write_text(json.dumps(result, indent=1) + "\n")
    (HERE / "per_photo.json").write_text("[\n" + ",\n".join(json.dumps(e) for e in each) + "\n]\n")


if __name__ == "__main__":
    main()
