# DisasterOps

Decision support for flood response, with a person in charge. Several small agents read satellite images, river data, public posts, population and roads. They write one situation report in which every figure points to its evidence and shows its range. An incident commander reviews, edits and approves it. Nothing is released without that approval.

It ships with two real drills: the May 2017 floods in southern Sri Lanka and Hurricane Harvey.

![The Sri Lanka drill: flood map with shelter routes, the report with evidence links, and the approval bar](docs/images/sri-lanka.jpg)

> This is a research and portfolio project. Do not use it to run a real emergency.

## What it does

- **Fixed workflow.** A LangGraph state machine with seven steps. Code and data choose the path, never model output.
- **Evidence for every figure.** A claim is checked against the records it cites before anyone sees it.
- **Calibrated ranges.** Conformal methods set the ranges, tuned on floods the models had not seen.
- **Conflicts are shown, not settled.** When sources disagree, the commander decides.
- **It declines.** When the data cannot answer, the report says so and names what is needed.
- **Posts are untrusted.** Public posts are screened, counted and labelled "unverified". They can never give instructions.
- **Approval covers one exact version.** Any later edit voids it. Every step goes into a hash-chained audit log.

## Results

Measured on disasters that were held out of training.

| Part | Result | For comparison |
|---|---|---|
| Flood map, Sri Lanka | 0.46 IoU | 0.17 with a simple threshold |
| Flood area ranges (target 90%) | 95% held the truth | |
| Public posts, Sri Lanka | 0.67 macro F1 | 0.59 with a word-count model |
| Public posts, Harvey | 0.71 macro F1 | 0.65 with a word-count model |
| Building damage, Harvey | 0.15 macro F1 | 0.14 when always guessing "no damage" |
| Benchmark, 150 tasks | 133 passed | 121 on the first run |

Read these limits with the table:

- **Building damage does not work on Harvey.** The model is no better than guessing there, so reports withhold the grades and ask for a field survey. A larger fine-tuned network failed in the same way (0.153).
- **The benchmark is no longer unseen.** Failures in the first run led to a rewrite of the step that picks a tool for each question. That step was tuned on a separate set of 67 questions.
- **Flood ranges are wide.** Half of the answered ranges are more than 10 times as wide as the true value.
- **The cautious flood mask misses its target on Sri Lanka.** It misses 14% of the water, against a target of 10%.
- **People in flooded buildings are undercounted.** On Sri Lanka the estimate is 39 people (range 0 to 4,051), and the hand labels give 405. Only 27% of the residents live where buildings are mapped.
- **Report quality is not measured.** A language model judge exists, but it needs at least 30 reports graded by people, and none have been graded yet. In a trial, a small local model missed most of the errors that were planted on purpose.

## Run it

You need Python 3.14 and Node 22.18 or later. Other Python versions from 3.12 may work but have not been tested.

**1. Create a Python environment in the project folder.**

Windows (PowerShell):

```powershell
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks the second line, use Command Prompt and run `.venv\Scripts\activate.bat`.

macOS or Linux:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
```

**2. Install everything.** Run these one at a time. Activate the environment again in every new terminal.

```bash
pip install -r requirements.lock
pip install --no-deps -e .
cd web
npm ci
npm run build
cd ..
disasterops init
```

The last command writes two access tokens and a database password to `.env`.

**3. Get the models and drills.** If someone gave you a finished `artifacts` folder, put it in the project folder and go to step 4. Otherwise build them once. This downloads about 2.5 GB. Set `DISASTEROPS_DATA_DIR` in `.env` first to choose where it goes.

```bash
python -m disasterops.data.download
python -m disasterops.ml.train flood
python -m disasterops.ml.train damage
python -m disasterops.ml.train social
python -m disasterops.data.scenario
```

**4. Start it.** Open http://127.0.0.1:8000 and sign in with a token from `.env`. The commander token can approve reports, the analyst token cannot.

```bash
disasterops serve
```

The first run also downloads a search model of about 90 MB.

Other commands: `disasterops run sri-lanka-2017`, `disasterops benchmark`, `disasterops verify-audit`.

SQLite is the default database. For PostGIS, run `disasterops init` and then `docker compose up --build`. The container reads the models and drills from `artifacts/`, so build those first.

## Tests

```bash
pytest
ruff check src tests
mypy
```

Tests that need the models are skipped until `artifacts/` exists.

Set `DISASTEROPS_TEST_POSTGRES_URL` to an empty database with "test" in its name to run the same tests on PostGIS. **They drop every table in it.**

## Documentation

- [Architecture](docs/architecture.md): workflow, evidence, approval, storage, security
- [Model cards](docs/models.md): training, results and limits of each model
- [Evaluation](docs/evaluation.md): the 150 tasks, all failures, and how to grade reports
- [Data](docs/data.md): sources, licences and known problems

## Data and licences

The code is MIT. The data is not, and models trained on it inherit its limits:

| Data | Used for | Licence |
|---|---|---|
| Sen1Floods11 | Flood model, Sri Lanka images | None stated by the publisher |
| xBD | Damage model, Harvey images | CC BY-NC-SA 4.0, non-commercial |
| HumAID | Post classifier, drill posts | CC BY-NC-SA 4.0, non-commercial |
| WorldPop | Population | CC BY 4.0 |
| OpenStreetMap | Roads and buildings | ODbL |
| GloFAS and ERA5 via Open-Meteo | Rivers and rain | CC BY 4.0 |

The procedures in `knowledge_base/SOP-*.md` were written for this project. They are not official guidance.
