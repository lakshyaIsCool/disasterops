# Model cards

Three small models run on a normal computer without a graphics card. All of them were tested on disasters that were left out of training. The full numbers are in `artifacts/models/*-metrics.json`.

None of these models is fit for a real emergency.

## Flood map

| | |
|---|---|
| Task | Mark water on Sentinel-1 radar images, 10 m pixels |
| Network | U-Net with a ConvNeXt-atto encoder pretrained on ImageNet, output at 20 m |
| Input | VV and VH backscatter and their difference |
| Training | 280 hand-labelled images from six flood events, 20 epochs, cross-entropy plus Dice loss |
| Checks during training | 31 images from the same six events |
| Calibration | 93 images from Bolivia, Mekong, Nigeria and Spain |
| Test | 42 images from Sri Lanka, May 2017 |

| Result | Same events (31) | Calibration events (93) | Sri Lanka (42) |
|---|---|---|---|
| IoU for water | 0.48 | 0.77 | **0.46** |
| Precision | 0.71 | 0.89 | 0.72 |
| Recall | 0.60 | 0.85 | 0.56 |
| Otsu threshold IoU, for comparison | 0.12 | 0.34 | 0.17 |
| 90% area ranges that held the truth | 100% | 100% | 95% |
| Water missed by the cautious mask (target 10%) | 8% | 7% | **14%** |

**How the ranges work.** A quantile regression predicts the share of water in an image from the model's own output. Conformal calibration then widens that range by the amount the hardest calibration event needed. A second threshold marks every place where water cannot be ruled out. Shelter sites must lie outside that cautious mask.

**Limits**

- The map misses 44% of the water in Sri Lanka. Flooded vegetation and narrow channels are hard to see in radar.
- The cautious mask misses 14% of the water there, more than its 10% target. A guarantee from past floods does not carry over to a new one.
- Using the hardest event for calibration was a decision made after the first Sri Lanka result came in too narrow. That makes the 95% figure somewhat optimistic.
- Radar shows where water is, not how deep it is.

## Building damage

| | |
|---|---|
| Task | Grade buildings as no damage, minor, major or destroyed, from an image before and one after |
| Network | Fixed ConvNeXt-atto features of both images with one trained linear layer |
| Training | 13,098 buildings from nine events: hurricanes, fires, earthquakes, a tsunami, a volcano and river flooding |
| Calibration | Each training event left out once |
| Test | 2,323 buildings in 43 images from Hurricane Harvey |

| Event left out | Macro F1 | Always guessing the largest class |
|---|---|---|
| Santa Rosa wildfire | 0.47 | 0.21 |
| Palu tsunami | 0.44 | 0.22 |
| Southern California fire | 0.43 | 0.23 |
| Guatemala volcano (68 buildings) | 0.39 | 0.19 |
| Hurricane Michael | 0.35 | 0.20 |
| Hurricane Matthew | 0.32 | 0.08 |
| Midwest flooding | 0.31 | 0.24 |
| Hurricane Florence | 0.26 | 0.23 |
| Mexico earthquake | 0.21 | 0.25 |
| **Hurricane Harvey (final test)** | **0.15** | **0.14** |

**It fails on Harvey.** The model calls almost every building undamaged, while 42% have severe damage. From above, a flooded house often looks intact. Fires and tsunamis leave rubble, and there the model is clearly better than guessing.

**What the system does about it.** The 90% ranges for building counts held the truth 91% of the time, but only because they are huge: on average 81% of all buildings in the image. When the range for severe damage covers more than half of the buildings, the report withholds the grades and asks for a field survey. That is what happens in the Harvey drill:

![The Harvey drill: images before and after, with a notice that damage is not graded](images/harvey.jpg)

**What was tried first.** A fully fine-tuned network reached 0.61 on events it had seen and 0.15 on Harvey. Its count ranges held the truth only 80% of the time, so it was wrong and too sure of itself. The smaller model replaced it because its error on a new event can be measured. That change was made after seeing the Harvey result.

## Public posts

| | |
|---|---|
| Task | Sort English posts into ten humanitarian topics |
| Network | MiniLM (`all-MiniLM-L6-v2`), fine-tuned for 2 epochs |
| Training | 17,110 posts from 16 disasters |
| Calibration | 7,984 posts from the Kerala floods, 2018 |
| Test | Sri Lanka floods 2017 (560 posts) and Hurricane Harvey (9,112 posts) |

| Result | Sri Lanka | Harvey |
|---|---|---|
| Macro F1 | **0.67** | **0.71** |
| Word-count model, for comparison | 0.59 | 0.65 |
| 90% label sets that held the truth | 92% | 92% |

**Limits**

- It has seen English only. In Sri Lanka most people post in Sinhala or Tamil, so their needs are missing from the counts.
- Posts show who has a phone, power and signal. A quiet area is not a safe area.
- "Not humanitarian" is weak in Sri Lanka (F1 0.25), so some counts include irrelevant posts.
- Post counts are always labelled "unverified" and cannot raise the alert level alone.
- The people who posted did not agree to this use. The project stores no names, and it masks handles, links, email addresses and phone numbers.

## Search

`all-MiniLM-L6-v2` without changes, combined with BM25. For 12 of the 13 procedure questions in the benchmark, the right passage was among the first four results.
