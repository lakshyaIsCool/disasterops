# Architecture

DisasterOps turns satellite images, river data, public posts, population and roads into one situation report. A person approves the report before anything is released. This page explains how the parts fit together and why they are built that way.

## One run, step by step

```mermaid
flowchart LR
  I[Check data feeds] --> S[Map water, set alert level]
  S -->|below threshold| M[Keep monitoring]
  S --> D[Assess buildings]
  S --> H[Read public reports]
  S --> P[Count people exposed]
  D --> A[Plan shelters]
  H --> A
  P --> A
  A --> E[Write and verify report]
  E --> G{{Commander decides}}
  G -->|approve| R[Release]
```

| Step | Agent | What it does | Code |
|---|---|---|---|
| Check data feeds | Intake | Validates every stream, drops readings from the future or outside physical limits, removes duplicate posts, screens posts for instructions | `agents/intake.py` |
| Map water | Situation Awareness | Runs the flood model, fits river return levels, compares radar with optical images, sets the alert level | `agents/awareness.py` |
| Assess buildings | Damage Assessment | Grades buildings on image tiles, or withholds the grades when their ranges are too wide | `agents/damage.py` |
| Read public reports | Humanitarian Signal | Counts posts by topic and place, labels them unverified | `agents/humanitarian.py` |
| Count people | Population Exposure | Overlays the flood ranges on the population grid, and counts the residents of mapped buildings that stand in water | `agents/exposure.py` |
| Plan shelters | Resource Allocation | Finds safe sites and open roads, then searches for the best trade-offs with NSGA-II | `agents/allocation.py` |
| Write report | Executive | Builds claims and actions, lists conflicts and refusals, runs the verifier | `agents/executive.py` |

The three specialists in the middle run in parallel. The allocation step waits for all of them.

## Design decisions

**The path is fixed.** LangGraph runs a graph with a set number of steps (`agents/graph.py`). Code and data choose the branch, never the output of a language model. Long chains in which agents talk to each other tend to pile up errors, and nobody can say afterwards why they took a turn.

**A language model is optional and can only choose words.** It receives verified claims, not posts and not images. Its draft of the summary is used only if every sentence cites a claim and repeats that claim's figures. If the draft fails, or no model is set up, a plain template is used. By default there is no language model.

**Agents reach tools through one door.** `ToolBox` in `agents/context.py` holds a list of allowed tools for each agent and a limit of 24 calls. Calls that are refused, fail or go over the limit are written to the audit log, as are the ones that succeed.

**Every figure needs evidence.** Agents write results to an evidence store as records with an ID, a source, a time, a trust level and a content hash. A claim lists the IDs it rests on. The verifier (`verification/verify.py`) then checks that:

1. each cited record exists,
2. each figure in the sentence matches a figure in those records, or an end of the claim's own range,
3. a claim with a range states that range,
4. a claim that rests only on public posts says so.

The check is plain code. A claim that fails is marked "unsupported", and the report cannot be approved until someone fixes it or a commander overrides it with a written reason.

**Conflicts stay visible.** The system looks for six kinds: radar against optical images, river model against observed flooding, casualty figures that disagree, reports from places without imagery, imagery that is out of date, and attempts to manipulate the system through posts. It lists both sides and does not pick a winner. The approval dialog asks the commander to tick each critical conflict as considered. That tick is a prompt in the interface, not a rule on the server.

**It declines.** When data is missing or a model has not been shown to work, the report has a refusal with the reason and what would be needed.

## Approval

A run always stops at "waiting for approval". The rules are enforced in `service.py`, not in the interface:

- Only the commander role can approve, reject, ask for changes or release. An analyst can review and edit.
- An approval names the SHA-256 fingerprint of the report. If the report changed since the commander opened it, the decision is refused.
- Any edit after approval cancels it.
- Release needs a valid approval. In this version it only records the release. Nothing is sent to anyone.

## Audit log

Each entry holds the hash of the entry before it, so a changed, missing or reordered entry breaks the chain. The database also has triggers that refuse updates and deletes on the log and on evidence. `disasterops verify-audit` checks the whole chain.

Someone with full control of the database could rewrite the complete chain. If that matters to you, copy the latest hash to another system on a schedule.

## Storage

| Table | Holds |
|---|---|
| `runs` | Status, steps, report, map layers |
| `evidence` | Evidence records with geometry |
| `approvals` | Every decision with the report fingerprint, person, role and comment |
| `audit_log` | The hash chain |

SQLite is the default, so the project runs without any setup. With PostGIS, geometry goes into a real `geometry(Geometry, 4326)` column. The same tests cover both.

Runs are processed one at a time, because each one holds several models and image stacks in memory.

## Retrieval

`retrieval/index.py` searches the procedures and past reports in `knowledge_base/`. It ranks passages by BM25 and by MiniLM embeddings, then merges the two rankings. Reports about past disasters are left out when they were published after the time of the incident, so a drill cannot read about its own future.

The Ask tab uses the same index. A small rule-based router picks one tool for each question, or says that the evidence does not cover it.

The list of possible shelters is separate, because it depends on the flood. Each run keeps the public buildings that stand outside the mapped water, and the Ask tab can list the ones nearest to a sector.

## Interface

React, TypeScript and Vite, with MapLibre for the map. The base map comes from the project's own files, so no outside tile server sees what you are looking at. Grey areas on the map are outside the base map, not sea.

FastAPI serves both the API and the built interface. Interactive API documentation is at `/docs` on a running server.

## Security

- Two access tokens, one for each role, compared in constant time. This is enough for a drill. A real deployment needs named accounts, because "Incident commander" does not say who approved.
- Links, handles, email addresses and phone numbers in posts are masked on ingestion.
- Posts that look like instructions are set aside and counted. The filter is not perfect, so it is not the main defence: the text of a post never reaches a language model or a decision, only topic counts do.
- The server listens on 127.0.0.1 by default. There is no TLS and no rate limit. Put it behind a proxy that has both before you expose it.
