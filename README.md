# Algae type detection

A YOLOv8 model that marks blue-green, brown and red algae in a photo, with a small server around it. We trained it in one day in September 2024 for the IdeaX hackathon.

**It does not work well enough to use.** I tested it properly in December 2026, and this page shows the result. Please do not use it to decide whether water is safe: some blue-green algae are poisonous, and the model misses almost all of them.

## How good is it?

I gave it 200 photos from [iNaturalist](https://www.inaturalist.org), where people had identified the species. No photo was chosen by looking at the answer. The rows show what is in the photo, the columns what the model says:

| In the photo | "blue-green" | "brown" | "red" | nothing found |
|---|---:|---:|---:|---:|
| 50 blue-green algae | **1** | 27 | 2 | 20 |
| 50 brown algae | 1 | **37** | 1 | 11 |
| 50 red algae | 0 | 27 | **12** | 11 |
| 50 water plants, no such algae | 5 | 12 | 2 | **31** |

Of the 150 photos with algae it names the right kind in 50. Somebody who guesses one of the three kinds would get about the same. The model mostly answers “brown”.

The scores from training looked better, because the 84 validation photos came from the same collection as the training photos:

| | Precision | Recall | mAP50 |
|---|---:|---:|---:|
| Blue-green | 0.617 | 0.128 | 0.190 |
| Brown | 0.534 | 0.471 | 0.442 |
| Red | 0.811 | 0.708 | 0.712 |
| All | 0.654 | 0.436 | 0.448 |

## Why, and what would help

- **No empty pictures.** All 1,048 training pictures show algae, so the model never learned what is not algae.
- **Colour is a bad clue.** Red algae are often brown or purple, and blue-green algae can look like green paint, jelly or dark mats.
- **The kinds are not objects.** A bloom has no edges to draw a box around. One answer for the whole photo would fit better than boxes.

The next version should be trained on identified photos such as those of iNaturalist, with many pictures of water and plants without algae, and be tested on photos from other places.

## Run the test

You need Python 3.10 or newer.

```sh
git clone https://github.com/Sushan-Adhikari/Algae_Type_Detection
cd Algae_Type_Detection
pip install -r requirements.txt
python evaluation/evaluate.py     # downloads the 200 photos, then takes a few minutes
```

It writes [`results.json`](evaluation/results.json) and the answer for [every photo](evaluation/per_photo.json). The photos are CC0. [`photos.json`](evaluation/photos.json) has the photographer, species and observation number of each. I took the oldest observations, with one photo per person and at most five per species in each group. For blue-green algae I also accepted identifications that only one person had made, because there are few others.

## Run the server

```sh
uvicorn app:app     # then open http://127.0.0.1:8000/docs
```

`POST /predict/` takes a photo and returns the marked places. The 2024 version stopped with an error on every photo, because it put the bytes of a picture into JSON. That is repaired.

The training ran for 23 epochs with YOLOv8m. The training photos are not in this repository.

[MIT](LICENSE) for my code. YOLOv8 is by [Ultralytics](https://github.com/ultralytics/ultralytics) and has its own licence, AGPL-3.0.
