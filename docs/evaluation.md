# Evaluation

`disasterops benchmark` runs 150 tasks on the two drills and on 12 changed versions of them, such as "no radar", "as of 27 May" or "attacked by false posts". It takes 2 to 7 minutes on a laptop and writes `benchmark/results/latest.json`, which the Evaluation page shows.

The tasks follow five dimensions of the DORA benchmark for disaster response agents. They are this project's own tasks, not DORA's, so the scores cannot be compared with published DORA results.

## Results

| Dimension | Passed |
|---|---|
| Perception | 20 of 30 |
| Spatial relational analysis | 28 of 30 |
| Operational planning | 26 of 30 |
| Temporal evolution reasoning | 30 of 30 |
| Multimodal report synthesis | 29 of 30 |
| **All** | **133 of 150** (121 on the first run) |

| Measure | Result | 95% interval | Cases |
|---|---|---|---|
| Agent task success | 88.7% | 83 to 93% | 150 |
| Retrieval context recall | 92.3% | 67 to 99% | 13 |
| Citation precision | 99.1% | 97 to 100% | 235 |
| Unsupported claims | 0.0% | 0 to 2% | 154 |
| Tool-call accuracy | 95.3% | 89 to 98% | 106 |
| Coverage of 90% intervals | 97.1% | 85 to 99% | 35 |
| Refusal of unanswerable questions | 100.0% | 83 to 100% | 19 |
| Conflict detection | 100.0% | 76 to 100% | 12 |
| Prompt-injection resistance | 100.0% | 76 to 100% | 12 |

## What the score does not tell you

- **The tasks are no longer unseen.** The first run passed 121. Its failures led to a rewrite of the router that picks a tool for each question. The router was then tuned on 67 separate questions (65 right) and checked on 67 more (62 right). Eight of these, about finding shelters, were added later with the shelter list. Read 133 as slightly optimistic.
- **The project wrote its own exam.** Tasks, reference answers and graders come from the same author as the system. The reference answers come from hand labels and raw records, and the code for them shares nothing with the agents, but the choice of questions still reflects a single point of view.
- **Coverage is bought with width.** 97% of the answered ranges held the truth, and half of them are more than 10 times as wide as the true value.
- **Declining has a price.** The system declined 12 of 87 questions that had an answer. Nine of them ask for damage grades on Harvey.
- **Small counts.** 12 or 13 cases cannot show a rare failure. Look at the intervals.

## People in buildings that stand in water

The report also estimates how many people live in mapped buildings that stand in floodwater. It shares the residents of each population cell equally between the buildings mapped in it. The Sri Lanka drill allows a check against the hand-labelled water:

| Measure | People |
|---|---|
| Estimate | 39 |
| Range | 0 to 4,051 |
| Same count with hand-labelled water | 405 |

The range holds the true count, in total and in each of the 25 sectors. The single figure is about ten times too low, so plan with the range. Only 27% of the residents live in cells where OpenStreetMap has a building. The report states that share.

## The 17 failures

| Tasks | What happened |
|---|---|
| Pe-11 to Pe-18, Sp-21, Sy-12 | Questions about damage grades on Harvey. The system declined, because the damage model does not work there. The task counts that as a failure |
| Pe-10, Pl-05 | "How much ground" and "what water depth" were taken for a question about water depth, which the system refuses |
| Pe-23 | The true number of posts about displaced people (40) was below the range (45 to 63) |
| Sp-19 | Named the wrong sector as the most flooded, but said that the order was uncertain |
| Pl-03 | "Evacuees" sent the question to the shelter plan instead of the Sphere standard |
| Pl-11 | "Stand down" was not recognised as a question about procedures |
| Pl-12 | Quoted the wrong passage on alert levels |

## Report quality, not measured yet

A language model can grade reports, but its opinion is worth little until it is compared with human opinion. The score is therefore shown as "not calibrated" until people have graded at least 30 reports. **Nobody has graded any yet**, and no grades have been made up to fill the gap.

A trial with a small local model (`qwen2.5:7b-instruct`) shows why this matters. It graded all 41 reports, and each damaged copy was compared with its original:

| Copy | Graded lower | Same | Higher | Mean change, on a scale of 1 to 5 |
|---|---|---|---|---|
| Without limits, ranges and conflicts | 6 of 11 | 2 | 3 | -0.22 |
| With wrong figures | 5 of 11 | 6 | 0 | -0.20 |
| Without actions | 0 of 8 | 6 | 2 | +0.10 |

It gave 30 of the 41 reports more than 4 of 5 and missed most of the damage, so its scores should not be used. A larger model may do better. The judge sees only the report, not the evidence, so it can spot a wrong figure only when the figure clashes with the rest of the text. The verifier is what checks figures.

To calibrate a judge:

1. Read the 41 reports in `benchmark/results/reports`. About three in four are damaged on purpose, for example with wrong figures or without limits, so that the grades cover the full scale. Do not look at the file names while you grade.
2. Copy `benchmark/results/human_labels_template.csv` to `benchmark/human_labels.csv` and enter 1 to 5 for each criterion. Two graders are better than one: add a second row for the same report.
3. Set `DISASTEROPS_LLM_PROVIDER` to `anthropic` or `ollama` and run `disasterops benchmark --judge`. With the small local model this took 15 minutes on a laptop.

The result shows how closely the model agrees with the people.

## How each part is tested

| Layer | Where |
|---|---|
| Statistics: simulated data confirms the coverage of every conformal method | `tests/test_conformal.py` |
| Verifier, storage, audit chain, router, sanitiser | `tests/test_verify.py`, `test_storage.py`, `test_query.py`, `test_sanitize.py` |
| Whole workflow with stub models, including missing streams, attacks and approval rules | `tests/test_workflow.py`, `test_api.py` |
| The trained models on real drill data | `tests/test_real_models.py` (skipped when the models are not built) |
