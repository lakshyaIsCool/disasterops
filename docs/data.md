# Data

The repository contains no raw data, no trained weights and no built drills. The licences of some sources do not allow commercial use, so you build these files yourself from public downloads.

```bash
python -m disasterops.data.download      # about 2.5 GB
python -m disasterops.data.scenario      # builds both drills, asks OpenStreetMap and Open-Meteo
```

Raw files go to `DISASTEROPS_DATA_DIR`. Keep that folder out of OneDrive, Dropbox and similar services.

| Source | What is used | Size | Licence |
|---|---|---|---|
| [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) v1.1 | 446 hand-labelled radar images from 11 events. For Sri Lanka also optical images and permanent water | 793 MB | The publisher states none and asks to be cited |
| [xBD](https://huggingface.co/datasets/kshitijrajsharma/xview2-xbd) | 3 of the dataset's files: 10 events, images before and after | 1.4 GB | CC BY-NC-SA 4.0 |
| [HumAID](https://huggingface.co/datasets/QCRI/HumAID-events) | Labelled posts from 19 disasters | 21 MB | CC BY-NC-SA 4.0 |
| [WorldPop](https://www.worldpop.org/) | People per 100 m cell, Sri Lanka 2017 | 36 MB | CC BY 4.0 |
| [OpenStreetMap](https://www.openstreetmap.org/copyright) | Roads, buildings, public buildings, places, coastline, rivers | 21 MB | ODbL 1.0 |
| [Open-Meteo](https://open-meteo.com/) | GloFAS river flow from 1984 to 2017 and ERA5 rainfall in 2017 | 1.4 MB | CC BY 4.0 |

Credits to show with anything you publish from these drills:

- Contains modified Copernicus Sentinel data 2017.
- Map data from OpenStreetMap contributors, ODbL.
- Images from Maxar Open Data through xBD, CC BY-NC-SA 4.0.

The screenshots in `docs/images` contain this data, so the same credits and licences apply to them.

The answer files in `benchmark/truth` are derived from the labels of Sen1Floods11, xBD and HumAID, and keep their licences.

Models trained on xBD and HumAID should be treated as non-commercial too.

## What is kept apart

| Data | Never used for training | Used for |
|---|---|---|
| Flood images | Sri Lanka | Test and first drill |
| Flood images | Bolivia, Mekong, Nigeria, Spain | Calibration |
| Building images | Hurricane Harvey | Test and second drill |
| Posts | Sri Lanka 2017, Harvey 2017 | Test and drills |
| Posts | Kerala 2018 | Calibration |

Hand labels for the drills go to `benchmark/truth/`. No agent reads that folder, only the benchmark does.

## Known problems

- **The drills look back.** OpenStreetMap is today's map, not the map of 2017. Some roads and buildings did not exist then.
- **Radar covers a sample.** The Sri Lanka drill has 25 image squares, not the whole south. Totals are for those squares.
- **River flow is modelled.** GloFAS is a global model, not a gauge. In Sri Lanka it stays below the 2-year flood level during a flood that killed more than 200 people. The report lists that as a critical conflict.
- **WorldPop is an estimate.** It spreads census counts over cells, and does not know who had already left.
- **Shelters are candidates.** The list holds schools, colleges and community centres from OpenStreetMap. It is not an official shelter list, and nobody has confirmed that a building is open or suitable.
- **Building coverage is patchy.** In the Sri Lanka squares only 27% of the residents live in a population cell with a mapped building.
- **Shelter sizes are assumed.** OpenStreetMap does not give the capacity of a school, so the plan uses 300 people for a school, 400 for a college and 150 for a community centre. Confirm them before use.
- **Harvey has no coordinates.** xBD image tiles come without a location in this copy, so that drill has no map and no shelter plan.

## Knowledge base

| Files | Origin |
|---|---|
| `HIST-*` | Short summaries of published reports by UNICEF, OCHA, UNDP and the US National Hurricane Center, with links |
| `STD-*` | Figures from the Sphere Handbook 2018 and the US National Weather Service, with links |
| `SOP-*` | Written for this project. **Not official guidance** |
