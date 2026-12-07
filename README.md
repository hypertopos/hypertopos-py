# hypertopos

> Business data as geometry that AI agents navigate — the core engine.

[![Test](https://github.com/hypertopos/hypertopos-py/actions/workflows/test.yml/badge.svg)](https://github.com/hypertopos/hypertopos-py/actions/workflows/test.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: BSL 1.1](https://img.shields.io/badge/license-BSL%201.1-orange.svg)](LICENSE.md)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19482069.svg)](https://doi.org/10.5281/zenodo.19482069)
[![PyArrow](https://img.shields.io/badge/format-PyArrow-red.svg)](https://arrow.apache.org/docs/python/)
[![Lance](https://img.shields.io/badge/storage-Lance-blueviolet.svg)](https://github.com/lance-format/lance)
[![MCP](https://img.shields.io/badge/MCP-compatible-green.svg)](https://modelcontextprotocol.io)
[![Version](https://img.shields.io/badge/version-0.14.0-%235500FF.svg)](pyproject.toml)

Describe your tables in a YAML file, run `hypertopos build`, and every entity gets a position relative to its own population — so "out of place", "similar", "drifting" and "different between groups" become distances you read instead of queries you write.

- **No model, no labels.** Every entity's anomaly score is calibrated against the population itself — at the 95th percentile at most 5 % of the population is flagged; each later row is flagged with probability at most α while the population does not move (marginal per-row guarantee; the batch share is random around α, not capped); `check_alerts` reports `alarm_rate_drift` when it does, and `population_drift` when later rows no longer follow the population; nothing is trained and nothing has to be annotated.
- **Explanations in the data's own columns.** `explain_anomaly` turns an anomaly's p-value into bits of evidence and splits them over the dimensions that carry it, so the parts add up to the whole.
- **One snapshot per reader, what-if on a branch.** A session keeps its answers while data keeps arriving; a recalibration or trial ingest runs on a copy-free branch, gets compared with main, then is promoted or deleted.

<p align="center">
  <img src="docs/images/demo-find-anomalies.svg" width="900"
       alt="An agent ranks anomalies with find_anomalies and explains the top one with explain_anomaly; the entity sits outside the p = 0.05 alarm-budget ring.">
</p>
<p align="center"><sub><i>Distance from the centre is each entity's evidence in bits (−log<sub>2</sub> p); the ring is the alarm budget, p = 0.05.</i></sub></p>

hypertopos is not a database, and not a machine learning model. It is a layer that turns relational data into a coordinate system where every entity gets a position derived from its relationships and the population around it. It complements SQL: the database answers *which rows match*; hypertopos answers *which entities are out of place, how that is changing, and why*.

This package is the core engine of a three-package family:

| Package | Role |
|---|---|
| **hypertopos** (this package) | Builds the sphere from YAML, computes the geometry, serves snapshot sessions and copy-free branches to Python code and the CLI |
| [hypertopos-mcp](https://github.com/hypertopos/hypertopos-mcp) | The agent interface — an MCP server over the same core, over stdio or local HTTP, with responses shaped for an agent's context window |
| [hypertopos-skills](https://github.com/hypertopos/hypertopos-skills) | Investigation workflows that give an agent judgement about which tool to reach for, and when |

**Get started** (two minutes). Needs Python 3.12+ and two CSV files — one per entity type:

```bash
pip install hypertopos                                     # the engine and the `hypertopos` command
hypertopos validate --config sphere.yaml                   # check the YAML and every source file, nothing written
hypertopos build --config sphere.yaml --output my_sphere   # compute μ, σ, θ and every entity's position
hypertopos info my_sphere                                  # what got built
```

`sphere.yaml` names the sources, the entity lines and which column links an event to its anchor:

```yaml
version: "0.1.0"
sphere_id: my_sphere

sources:
  customers:
    path: customers.csv
  orders:
    path: orders.csv

lines:
  customers:
    source: customers
    key: customer_id
    role: anchor
  orders:
    source: orders
    key: order_id
    role: event

patterns:
  order_pattern:
    type: event
    entity_line: orders
    relations:
      - line: customers
        direction: in
        key_on_entity: customer_id
    event_dimensions:
      - column: amount
```

Then, from Python:

```python
from hypertopos import HyperSphere

hs = HyperSphere.open("my_sphere")
with hs.session("analyst") as session:
    nav = session.navigator()

    polygons, total, _, _ = nav.π5_attract_anomaly("order_pattern", top_n=5)
    print(f"{total} anomalous orders")
    for p in polygons:
        print(p.primary_key, round(p.delta_norm, 2))

    top = polygons[0].primary_key
    for d in nav.explain_anomaly(top, "order_pattern")["top_dimensions"]:
        print(d["dim"], f"{d['pct_of_total']:.0f} %")
```

That's it. You get a sphere — the built, navigable geometry of one dataset, stored as Lance datasets under one directory:

```
my_sphere/
├── _gds_meta/
│   ├── sphere.json            # population statistics (μ, σ, θ) per pattern — read first on every open
│   ├── calibration/           # the current fit per pattern
│   ├── calibration_history/   # one epoch per build or recalibrate
│   └── branches/              # what-if branches, empty until you create one
├── points/customers/          # entity data per line (Lance)
├── points/orders/
└── geometry/order_pattern/    # delta vectors, delta_norm, edges per pattern (Lance)
```

> [!TIP]
> Run `validate` before every `build`. It parses the YAML and checks that every source file exists without writing anything; `build` fails late on the same problems after loading the data.

> [!NOTE]
> Paths under `sources:` resolve relative to the YAML file, not to your shell. On Windows, `python -m hypertopos.cli.main …` works wherever the `hypertopos` script is not on `PATH`.

## On Spark

Event tables that live in Spark (Databricks, a lakehouse, a cluster) need no YAML: one call goes from a DataFrame of events to a DataFrame of scored entities. The per-entity aggregation runs on the executors, and only one row per entity reaches the driver.

<p align="center">
  <img src="docs/images/demo-spark.svg" width="900"
       alt="A data scientist calls find_anomalies on a Spark DataFrame of payment events grouped by segment, with each segment scored against its own accounts, shows the three most distant entities, then calls explain on A000335">
</p>
<p align="center"><sub><i>Real output on synthetic data. A000335 is flagged by its conformal p-value; <code>explain</code> names the dimension that drives its score.</i></sub></p>

```bash
pip install "hypertopos[spark]"        # on Databricks, plain `%pip install hypertopos`
```

```python
from hypertopos.datasets import synthetic_aml
from hypertopos.spark import explain, find_anomalies

data = synthetic_aml(n_accounts=1_000, seed=1)            # labelled synthetic payments, no download
tx = spark.createDataFrame(data.transactions.to_pandas())
accounts = spark.createDataFrame(data.accounts.to_pandas())
events = tx.join(accounts.select("account", "segment"), tx.from_account == accounts.account)

result = find_anomalies(events, entity="from_account", counterparty="to_account",
                        amount="amount", time="ts", group_by="segment", score_per_group=True)
result.orderBy("anomaly_score", ascending=False).show(3)
explain(result, entities=["A000335"]).show(2)
```

Real output (Databricks serverless, the snippet above as written):

```
+-------+------------------+----------+--------------------+-----------------+------------------+--------------------+--------+-----------------+
| entity|     anomaly_score|is_anomaly|             p_value|   score_rank_pct|        delta_norm|         top_reasons| segment|calibration_scope|
+-------+------------------+----------+--------------------+-----------------+------------------+--------------------+--------+-----------------+
|A000998|0.9992826398852224|      true|0.002865329512893...|99.85652797704448| 7.382986545562744|[{round_amount_sh...|  retail|            group|
|A000497|0.9983498349834984|      true|0.006578947368421052|99.66996699669967| 5.977622985839844|[{round_amount_sh...|business|            group|
|A000335|0.9978479196556671|      true|0.004297994269340974|99.71305595408896|10.616399765014648|[{amount_min_out,...|  retail|            group|
+-------+------------------+----------+--------------------+-----------------+------------------+--------------------+--------+-----------------+
only showing top 3 rows
+-------+---------------+------------------+-----------------+------------------+------------------+-----------------+---------+
| entity|            dim|             value|               mu|             sigma|             delta|     pct_of_total|direction|
+-------+---------------+------------------+-----------------+------------------+------------------+-----------------+---------+
|A000335| amount_min_out|3.1223649978637695|2.811126708984375|0.7785825133323669|0.3997499942779541|20.71021933309894|    above|
|A000335|burst_max_daily|              20.0|7.682925224304199|2.3204309940338135| 5.308097839355469|12.53448394386512|    above|
+-------+---------------+------------------+-----------------+------------------+------------------+-----------------+---------+
only showing top 2 rows
```

`A000335` made 20 payments on its busiest day, against about 8 for retail accounts (+5.3 σ), and in the labels of `data.accounts` it is one of the planted fan-out accounts. The other two are not laundering, only unusual: a larger share of their payments are round amounts than almost any account in their segment. That is what a distance from the population measures, and the labels let you measure how a detector does on the same data. With `score_per_group=True` each segment is scored against its own accounts, so `p_value` 0.003 means about three retail accounts in a thousand are as far out. `pct_of_total` is a dimension's share of the score's evidence, which is measured on ranks, so a dimension can carry a share at a modest deviation. `explain` shows where every number comes from. Without `score_per_group`, the default with a `time` column also scores how unusually each entity's activity changed between the two halves of the period, the same score a sphere built from the events gives (`score_axes=("mahal",)` leaves it out). `score(new_events, like=result)` scores the next batch against this calibration on the executors, and `sphere_of(result)` hands the same geometry to an agent through the MCP server.
Everything else, from column roles and the 23 dimensions to time handling, the cache and the CLI, is in [hypertopos on Spark](docs/spark.md). To run the whole flow on labelled synthetic data, open the [quickstart notebook](docs/examples/spark-quickstart.ipynb) on Databricks or locally.

## See it in action

Real output from the YAML above on a 40-customer, 313-order CSV pair (three orders carry amounts an order of magnitude above the rest):

```text
$ hypertopos validate --config sphere.yaml
Valid: my_sphere (2 sources, 2 lines, 1 patterns, 0 composite lines, 0 temporal configs)

$ hypertopos build --config sphere.yaml --output my_sphere
Built: my_sphere

$ hypertopos info my_sphere
Sphere: my_sphere
Path:   …/my_sphere

Lines (2):
  customers                       role=anchor    rows=40  cols=3
  orders                          role=event     rows=313  cols=4

Patterns (1):
  order_pattern                   type=event     entity=orders  dims=2

Total disk size: 104.3 KB
```

The Python snippet above, on that sphere:

```text
16 anomalous orders
ORD-0311 8.46
ORD-0312 8.46
ORD-0313 8.46
ORD-0053 1.75
ORD-0020 1.71
amount 100%
```

`delta_norm` is the order's distance from the population centre, measured in σ; the three planted orders sit at 8.46 while the next one is at 1.75. `explain_anomaly` attributes the whole distance to `amount` — the only event dimension in this sphere — as a share of `delta_norm²`.

<p align="center">
  <img src="docs/images/demo-drift-solid.svg" width="900"
       alt="find_drifting_entities ranks drift; get_solid replays the top entity's slices back inside θ.">
</p>
<p align="center"><sub><i>With a temporal configuration, every entity also keeps a history of positions; each slice's distance is its real <code>delta_norm_snapshot</code>.</i></sub></p>

## How it works

![hypertopos overview](docs/images/hypertopos-overview.svg)

**Build.** `hypertopos build` reads the sources named in the YAML, computes the population statistics every coordinate is measured against (μ, σ and the threshold θ per dimension — the calibration), and writes the sphere: points, delta vectors, edges and temporal history as Lance datasets. Later batches are ingested into the same sphere with `hypertopos sphere ingest` or `GDSBuilder.incremental_update`, without a full rebuild.

**Navigate.** A session opens on the sphere and moves through it with twelve navigation primitives (π1–π12): walking along a line of entities, jumping across a relationship, diving into an entity's history, and the attractors — π5 `attract_anomaly`, boundary, hub, cluster, drift, trajectory, population comparison and regime change. Each step is stateful: where you are determines what you see next. Opening a sphere reads a few kilobytes of metadata; everything else is loaded as navigation requires it.

**Read a verdict.** Every stored `is_anomaly` comes from one of two rules: a calibrated pattern flags an entity when its conformal p-value is inside the alarm budget (`conformal_p ≤ 1 − anomaly_percentile/100`), an event, mixture or discrete pattern when its `delta_norm` reaches θ. A θ pattern has no p-value, so its results carry no `conformal_p`. `nav.calibration_state(pattern_id)` says which rule stands behind a pattern's verdicts and whether it still holds — `{status, guarantee, scope, n_ref, calibrated_at}` — and MCP tools and Spark's `calibration_status` report it in the same words. Per-dimension evidence reads `{dim, z | delta, pct_of_total}`, with the share in percent and the dimension by its bare name (`tx_count`).

**Stay consistent.** A session reads one consistent snapshot of the sphere — the state current when it opened. Ingests and recalibrations by other processes do not change its answers mid-investigation. A session sees its own `recalibrate` immediately, and every recalibration records a calibration epoch exactly as a rebuild does, so `compare_calibrations` can show what moved between any two fits.

> [!IMPORTANT]
> A session does not see new data until you ask for it. `session.is_stale()` returns a `SnapshotStatus` whose `stale` flag says a newer state exists; `session.refresh()` moves the session to it. Nothing refreshes on its own.

**Try things on a branch.** A sphere branch is a what-if workspace created without copying data; writes on a branch never touch main.

![Sessions and branches](docs/images/sessions-and-branches.svg)

*Sessions never change under you; branches never touch main.*

Continuing inside the `with` block of the snippet above — recalibrate on a branch without the top anomaly in the baseline, compare, then keep or drop the result:

```python
    result = session.recalibrate("order_pattern", branch="trial", exclude_keys=[top])
    print(result["n_excluded"], result["old_theta_norm"], result["new_theta_norm"])

    diff = nav.compare_branches("order_pattern", "trial")
    print(diff.flipped_in, diff.flipped_out, round(diff.jaccard, 2))

print(hs.promote_branch("trial"))   # replay the branch's recalibrations and ingests on main, then delete it
# hs.delete_branch("trial")         # or discard it; main is unchanged
```

Real output on the sphere above:

```text
1 1.2203 1.3675
1 0 0.94
PromoteReport(name='trial', recipes_replayed=1, versions_before={'order_pattern': 7}, versions_after={'order_pattern': 10})
```

One entity was excluded from the fit, θ moved from 1.22 to 1.37, one order became anomalous on the branch (`flipped_in`), none stopped being anomalous, and the two anomaly sets overlap at 0.94 Jaccard. `exclude_keys` fits the population statistics without those entities while still scoring every entity. Promoting replays the branch's recipes on main and verifies that the replayed fit matches.

> [!TIP]
> Always pass `branch=` together with `exclude_keys`. Without it the recalibration lands on main, and the only way back is another recalibration.

> [!WARNING]
> `promote_branch` is refused when main has moved since the branch was created — compare, then recreate the branch from the current main. `delete_branch` and `promote_branch` are also refused while an open session reads the branch; close those sessions first.

The same workflow is available from the CLI (`hypertopos sphere branch`, `hypertopos sphere ingest --branch`) and to agents through the [MCP server](https://github.com/hypertopos/hypertopos-mcp).

For the full picture: [Introduction](docs/introduction.md) · [Core Concepts](docs/concepts.md) · [Architecture](docs/architecture.md)

## Common commands

```bash
hypertopos validate --config sphere.yaml                        # parse the YAML, check every source file; writes nothing
hypertopos build --config sphere.yaml --output my_sphere        # full build; --force overwrites an existing directory
hypertopos build --config sphere.yaml --output my_sphere \
    --no-temporal --no-chains --no-edges                        # skip stages for a fast iteration build
hypertopos info my_sphere                                       # lines, patterns, disk size

hypertopos sphere health my_sphere --exit-code-on-critical      # CI gate: ok / warning / critical, exit 2 on a HIGH alert
hypertopos sphere validate my_sphere --strict                   # structural check; --strict turns calibration warnings into errors
hypertopos sphere diff old_sphere my_sphere --json              # pattern inventory and calibration drift between two builds

hypertopos sphere ingest my_sphere --points new_orders.csv --pattern order_pattern            # append new or changed entities, no rebuild
hypertopos sphere ingest my_sphere --points new_orders.csv --pattern order_pattern --branch trial   # same, on a branch only
hypertopos sphere ingest my_sphere --points new_orders.csv --pattern order_pattern --finalize       # last batch: global ranks + index rebuild

hypertopos sphere branch list my_sphere                         # what exists, with recipe counts and staleness
hypertopos sphere branch create my_sphere trial --purpose "recalibrate without top anomaly"
hypertopos sphere branch promote my_sphere trial                # replay the branch's recipes on main, then delete it
hypertopos sphere branch delete my_sphere trial                 # discard it; main is unchanged

hypertopos spark find-anomalies --input tx.parquet --entity from_account \
    --counterparty to_account --amount amount --time ts --show 20   # events on Spark -> scored entities (hypertopos[spark])
```

Every `hypertopos sphere …` subcommand takes `--json` for machine-readable output. See the [full command reference](#full-command-reference) below.

> [!NOTE]
> An `edges/` adjacency table is only written for event patterns with two or more relations to the same anchor line (sender and receiver accounts, for example). It powers graph traversal — paths, flows, contagion — and `--no-edges` skips it.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `error: output directory 'my_sphere' already exists. Use --force to overwrite.` | Add `--force`, or build into a new directory. |
| `error: output directory '…' has branches ['trial']; delete them first (--force does not delete branches).` | `hypertopos sphere branch delete` (or `promote`) every branch, then build. |
| Creating a branch on Windows fails with a message about the 260-character path limit | Branch files live under `<dataset>/tree/<branch>/`, which can push paths past Windows' limit. Move the sphere to a shorter directory, use a shorter branch name, or enable long paths in Windows (`LongPathsEnabled`). |
| `Validation errors:` / `Source 'orders': file not found: …` | Source paths resolve relative to the YAML file's directory, not the shell's. |
| `error: not a sphere directory (no _gds_meta/sphere.json): …` | Point `info` and `sphere …` at the directory that contains `_gds_meta/sphere.json`. |
| `sphere validate` prints `dim_quality warning (sparse_dim) on dim 'amount'` | The dimension is mostly-zero with rare nonzero values — gaussian z-score assumption is wrong. Declare `kind: bernoulli` (presence/absence) or `kind: poisson` (count) in the sphere YAML, or split the column into a binary `is_active` dim and a continuous `value_when_active` dim. |
| `sphere validate` prints `dim_quality warning (dominant_dim_mass)` | One dimension carries most of the tail variance — the pattern is effectively a one-dimension detector. Add independent dimensions or split the column. |
| A session keeps returning the same answers after an ingest | Sessions are pinned to a snapshot. `session.is_stale()`, then `session.refresh()`. |
| `promote_branch` refused: main moved since the branch was created | `compare_branches` to see what differs, then delete the branch and create it again from the current main. |
| `delete_branch` / `promote_branch` refused: a session reads the branch | Close every session opened with `branch=` first. |
| Lance warns `KMeans: more than 10% of clusters are empty` during build | The dataset is too small for a meaningful vector index; the warning is informational and the build is complete. |
| Rebuilding the sphere after a data update | Keep the old sphere until you have compared alarms and rankings on the rebuilt one — calibrated scores depend on the reference population. `compare_calibrations` shows what moved. |

## What's different

Every capability below comes from one decision: an entity is a point in a space calibrated on its own population. The same coordinate answers anomaly, similarity, drift and group questions, so the answers stay comparable and explainable in the data's own dimensions.

### A coordinate system that calibrates itself

| Capability | What it does | Instead of |
|---|---|---|
| Population-relative coordinates | `delta = (shape − μ) / σ` per dimension; one vector serves anomaly, clustering, drift and comparison | Learned embeddings with latent dimensions that need retraining when the data shifts |
| Calibrated anomaly score | Continuous anchor patterns score each entity on rank-Gaussian, shrunk-covariance Mahalanobis distance plus, when an event line with an edge table exists, its motion against the population's velocity field (`score_axes`, nearest-peer distance opt-in); a conformal p-value against the fitted population makes `is_anomaly` an alarm budget: at the 95th percentile at most 5 % of the population is flagged; each later row is flagged with probability at most α (on smaller calibrations via out-of-fold scores; on larger ones the difference is within noise; the batch share is random around α, not capped); `check_alerts` reports `alarm_rate_drift` when later rows exceed it and `population_drift` when they no longer follow the population | Choosing a contamination rate or a hand-tuned cut-off, or trusting a p-value from a Gaussian null the data does not follow |
| Self-calibrating threshold | θ is a percentile of the population's own `delta_norm` — per group when a pattern declares `group_by_property` — for event, mixture and discrete patterns | Choosing a contamination rate or a hand-tuned cut-off |
| Per-group calibrated references | `score_per_group` (Spark `find_anomalies`, pattern YAML) scores each `group_by` group against its own calibrated reference, so `is_anomaly` means rare within the group and each group has its own budget; groups too small to flag anyone are pooled, `score_group` / `calibration_scope` name the reference, and `recalibrate` refits every group | One global cut-off that floods the alarms with the largest or most volatile group, or one model per segment maintained by hand |
| Distribution-aware dimensions | Each dimension declares a kind (gaussian, poisson, bernoulli), detected or set with `kind:` on precomputed dimensions; `sphere_overview` flags dead, sparse and dominant dimensions with concrete advice | One metric for every feature, and silent garbage when a feature breaks its assumption |
| Calibration epochs | Every build and `recalibrate` records an epoch and its calibration reference; `compare_calibrations` shows per-dimension μ / σ / θ drift, and on patterns that θ decides `theta_sensitivity` shows whether it sits near a cliff | No record of how the coordinate system itself moved |
| Hidden influencers | On patterns that θ decides, `find_calibration_influencers` measures each entity's leave-one-out impact on the calibration and names the ones that distort it; on calibrated patterns a branch recalibration with `exclude_keys` shows what a suspect does to the reference | Explaining predictions while the baseline itself is contaminated |

### Explanations and confidence

| Capability | What it does | Instead of |
|---|---|---|
| Named attribution | `explain_anomaly` turns the p-value into bits of evidence (`−log2 conformal_p`) and splits them exactly over the scoring axes and the real dimensions; on patterns that θ decides, by each dimension's share of `delta_norm²` | SHAP / LIME approximations over a trained model |
| Evidence by axis | `hypertopos.spark.axis_evidence` (and `FrozenCalibration.row_evidence`) splits each entity's bits of evidence between values that are extreme against the population and activity that changed against the population's own flow | One score that cannot say whether an entity is extreme or has changed |
| Alternative hypotheses | `find_diverse_explanations` returns disjoint dimension sets that each explain the anomaly | One explanation and a manual search for "what else could it be" |
| Error-controlled detection | The alarm budget on every calibrated pattern; a cell gate (hypergeometric enrichment, Benjamini-Hochberg or Storey over cells) that names the regions holding more anomalies than their size predicts; a `calibration_age` alert when the reference gets old | A ranked list with no statement about false alarms or where they concentrate |
| Limits of a calibration | `hypertopos.spark.calibration_card` states what a calibration can see: the smallest p-value a fitted entity can get, whether the population or a group can flag anyone at all, the groups pooled for being too small, and the dimensions where one value holds nearly every entity | Reading "no anomalies" as "nothing unusual" when the population was too small to flag anyone |
| What the flags are made of | `calibration_card` reports `flag_drivers`, the share of the flagged entities led by each dimension, and `one_sided`, the entities with no incoming events and how many of them are flagged | Flags read one by one, with no view of what most of them rest on |
| One record per entity | `hypertopos.spark.evidence_record` returns one row per entity with its p-value, flag, evidence in bits, top reasons with the measured value and its population rank, notes on what limits the evidence (with `range_notes=True`, also the dimensions where the value is above the whole population), and the calibration it comes from | A case file assembled by hand from several outputs |
| Population drift alert | `check_alerts` raises `population_drift` when the rows written since a calibration no longer follow the calibrated population (their p-values or a dimension's values), with the same test as Spark's `calibration_status`, also when the flagged count looks normal | Watching the alert count and missing a population that moved without raising it |
| The contract behind a verdict | Every verdict names the calibration it rests on: `calibration_state(pattern_id)`, the MCP `calibration` object and Spark `calibration_status` report `status` (`ok`, `stale`, `drift` or `untested`), `guarantee` (`marginal` or `none`), `scope`, `n_ref` and `calibrated_at` in the same words, and calibrated patterns carry no θ-based evidence that could contradict the stored verdict | Trusting a flag without knowing whether its calibration still holds, or reading two thresholds that disagree |
| Verdicts an agent can act on | `assess_anomaly_certainty`, `consensus_classification`, `calibration_drift_report`, `theta_sensitivity_report` return a verdict with its rationale | Stitching several low-level calls and interpreting them by hand |
| Anomaly by absence | `find_density_gaps` finds combinations that are missing from the population; `find_conformance_violations` checks declared rules | Outlier detection, which only sees extremes that exist |

### Time

| Capability | What it does | Instead of |
|---|---|---|
| Entity trajectories | Each entity keeps a history of its position; `find_drifting_entities` ranks displacement and says whether it moves toward or away from normal | Metric time series with no notion of position or direction |
| Drift you can attribute | `decompose_drift` splits drift into the entity's own movement and the population's recalibration | Drift magnitude, where a moving baseline and a changing entity look the same |
| Population shifts | `find_regime_changes` and `compare_time_windows` detect when the population itself changed; `find_lead_lag` finds which pattern moves first | Model-prediction drift monitors |

### Graphs, chains and motifs

| Capability | What it does | Instead of |
|---|---|---|
| Graph structure as geometry | PageRank, betweenness, community and clustering become dimensions; `edge_dim_aggregations` bake per-edge signals into each entity's position | A separate graph database joined by hand |
| Propagation with a control group | `contagion_score` and `propagate_influence` compare connected neighbourhoods against a control; `find_witness_cohort` finds similar but unconnected entities that confirm a pattern | PageRank-style topology with no behavioural baseline |
| Graph tools ready at open | A build stores the edges sorted by source and by target with per-node neighbour statistics, so the first motif, chain or graph call of a session opens the adjacency index without grouping every edge; motif rankings come back in the same order, under the same seeds, on every run | Regrouping millions of edges on every session's first graph call |
| One-call root cause | `trace_root_cause` returns a bounded evidence graph: witnesses, counterparties, contamination, hubs | Four or more manual calls |
| Scored edges and motifs | `score_edge` scores one relationship; `find_high_potential_motifs` scores fan-out, fan-in, cycles, structuring, split-recombine and bipartite bursts; `find_motif_by_hops` takes any hop sequence | Subgraph queries that match shapes but cannot rank them by rarity |
| Chain investigation | `find_chains_with_coherent_anomaly` finds chains whose consecutive members are anomalous in the same way; `investigate_chain` and `chain_full_loop_summary` return a verdict with its evidence; `generate_sar_rationale` drafts the narrative. Chains found by other systems load as anchor lines | Per-chain SQL and a blank page for the report |

### What-if

| Capability | What it does | Instead of |
|---|---|---|
| Counterfactuals | `simulate_edge_removal` and `simulate_dimension_change` recompute an entity against the fixed calibration with an edge removed or a value overridden | An explicit causal model, or rebuilding to find out |
| Branches | A copy-free branch takes a recalibration without suspected influencers (`exclude_keys`) or a trial ingest; `compare_branches` lists who flips in or out of anomaly; promote replays the change onto main, delete discards it | Copying the sphere, rerunning, and diffing by hand |

### Running it

| Capability | What it does | Instead of |
|---|---|---|
| Snapshot sessions | Every session reads one consistent snapshot while builds, ingests and recalibrations land; `is_stale()` and `refresh()` move it on | Pausing ingestion, or two reads of the same question that disagree |
| Incremental ingest | `incremental_update` adds, changes and removes entities without a full rebuild | Rebuilding from source for every batch |
| Version cleanup | `HyperSphere.cleanup_versions` and `hypertopos sphere cleanup` remove the dataset versions that updates leave on disk once a newer version superseded them more than `older_than` ago; the latest version is always kept, and cleanup is refused while a branch exists or an open session pins an older version | A sphere that grows with every update, or deleting dataset files by hand |
| Operations CLI | `hypertopos sphere health`, `validate` and `diff` give CI gates and drift between two builds; vector-index health is reported before trajectory tools rely on it | Hand-rolled validation scripts |
| An agent surface | The MCP server runs over stdio or HTTP with a session per agent and compact, strict-JSON responses sized for a context window | Wrapping a database in ad-hoc tools |
| On Spark | `hypertopos.spark.find_anomalies(df, entity=…, …)` aggregates events per entity on the executors and returns a DataFrame with the calibrated anomaly score, flag, conformal p-value and the dimensions behind each score; with a `time` column the score also weighs how unusually each entity's activity changed between the two halves of the period (`score_axes`, the `current` axis), so it equals the score a sphere built from the same entities and events gives; `explain` breaks it down, `sphere_of` hands it to an agent. Runs on classic clusters and Spark Connect, including Databricks serverless | Exporting events, building features by hand and running a detector outside the cluster |
| Frozen scoring | `FrozenCalibration` (and `hypertopos.spark.score` on executors) scores new data against a fixed population without recalibrating (the new window has the calibration window's length); `hypertopos.spark.calibration_status` tells from one `score(..., dimensions=True)` batch whether the data still matches the calibration (`ok`, `drift`, `window_mismatch` when the window's length differs), also per group for a calibration with `group_by`, and its results can be appended to a table on every run; a calibration saved on persistent storage serves later scheduled jobs (`sphere_of(path)`, `hypertopos spark score`), and `explain` names the dimensions behind each alert | Refitting the detector on every batch, so yesterday's and today's scores are not comparable |
| Select by position | `dimension_ranks=True` on `find_anomalies` and `score` adds `dimension_rank_pct`, where each entity's value sits in the calibrated population per dimension, 0-100, so entities are selected in plain SQL | Recomputing percentiles from the events for every question |
| What changed between two runs | `hypertopos.spark.compare` joins two `score` results of the same calibration and names each entity's transition: entered, left, stayed, appeared or disappeared | Diffing two flag lists by hand, across calibrations that are not comparable |
| A population to share | `Sphere.export_reference` saves a calibration without its entity table, keys and states, so another team scores its own events against it | Handing over the entity data to share a reference population |
| Data to try it on | `hypertopos.datasets.synthetic_aml` generates a labelled payments dataset with six laundering patterns | Hunting for a public dataset before the first call |

### What changes in practice

| Problem | Typical approach | With hypertopos |
|---|---|---|
| Find what is unusual | Engineer features, train a model, pick a contamination rate, retrain on shift | Build from YAML, call `find_anomalies` — the score is calibrated on the population |
| Say why it is unusual | Feature importance from a model you have to trust | `explain_anomaly` — the evidence in bits, split over real dimensions; `find_diverse_explanations` for alternatives |
| Know it is not a fluke | Rerun with other thresholds, ask a domain expert | `find_witness_cohort` for unconnected look-alikes, `conformal_p` and the alarm budget for every flag, the cell gate for where they cluster |
| Find the cause | Explain, then counterparties, then contagion, then hubs | `trace_root_cause` in one call |
| Catch layering and typologies | Rule engines and rare-pair SQL | `score_edge`, `find_high_potential_motifs`, `find_motif_by_hops`, and chain investigation with a verdict |
| See behaviour change | Export to a time-series database and set manual alerts | `find_drifting_entities` with direction; `decompose_drift` to separate entity from baseline |
| Compare across datasets | Align schemas and units | Compare `delta_norm` directly — it is measured in σ in every sphere |
| Change the baseline safely | Copy production, rerun, diff by hand | `recalibrate(..., branch="trial", exclude_keys=[...])`, `compare_branches`, then promote or delete |
| Read while data arrives | Pause ingestion or accept inconsistent reads | Snapshot sessions with `is_stale()` / `refresh()` |

## Benchmarks

Validated on three domains with the same engine, zero domain rules, zero labels:

| Domain | Dataset | Key result |
|--------|---------|------------|
| Banking | Berka (Czech, real data) | 85.5% recall on loan defaults |
| AML | IBM AML (synthetic) | 80.4% recall, zero labels |
| Transport | NYC Yellow Taxi (7.6M trips) | 8/8 anomaly categories detected |

Benchmark scripts and data preparation are included. Results were reproducible at the release they were measured on. Numbers are from the pre-0.1.0 validation run and have not been re-evaluated against recent releases.

Full results: [Benchmarks](docs/benchmarks.md)

## Full command reference

<details>
<summary><b>CLI</b> (click to expand)</summary>

| Command | What it does |
|---|---|
| `hypertopos validate --config FILE` | Parse the YAML and check every source file without building |
| `hypertopos build --config FILE [--output DIR] [--force] [--verbose] [--no-temporal] [--no-chains] [--no-edges] [--label-aware-calibration]` | Build the sphere. `--output` overrides the YAML's output directory; `--force` overwrites an existing one (never one that has branches); the `--no-*` flags skip stages; `--label-aware-calibration` is a no-op unless the YAML declares a `label_audit` block |
| `hypertopos info DIR` | Lines, patterns and disk size of a built sphere |
| `hypertopos sphere health DIR [--json] [--exit-code-on-critical]` | Health status `ok` / `warning` / `critical` with alert counts; exit 2 on critical when asked |
| `hypertopos sphere validate DIR [--strict] [--json]` | Structural integrity check; `--strict` promotes calibration and dimension-quality warnings to errors |
| `hypertopos sphere diff OLD NEW [--json]` | Pattern inventory and calibration drift between two built spheres |
| `hypertopos sphere ingest DIR --points FILE [--pattern ID] [--recalibrate auto\|force\|never] [--reindex] [--finalize] [--branch NAME] [--json]` | Append a table of new or changed entities (`.arrow`, `.parquet`, `.csv`, `.csv.gz` with a `primary_key` column) to a pattern; `--pattern` is optional when the sphere has exactly one |
| `hypertopos sphere branch {list,create,delete,promote} DIR [NAME] [--purpose TEXT] [--json]` | Manage sphere branches |
| `hypertopos sphere cleanup DIR [--older-than-hours H] [--json]` | Remove dataset versions that builds, ingests and recalibrations leave on disk once they were superseded more than `H` hours ago (default 24); the latest version of every dataset is kept |

</details>

<details>
<summary><b>Python API map</b> (click to expand)</summary>

| Object | Entry points |
|---|---|
| `HyperSphere` | `open(path, branch=None)`, `session(agent_id, branch=None)`, `create_branch(name, purpose=…)`, `branches()`, `delete_branch(name)`, `promote_branch(name)` → `PromoteReport` |
| `HyperSession` | `navigator()`, `sphere()`, `is_stale()` → `SnapshotStatus`, `refresh()`, `recalibrate(pattern_id, branch=…, exclude_keys=…)`, `close()`; usable as a context manager |
| `GDSNavigator` | The twelve primitives (`π1_walk_line` … `π12_attract_regime_change`), `explain_anomaly(primary_key, pattern_id)`, `compare_branches(pattern_id, branch, other=None, top_n=20)` → `BranchDiffReport`, and the analysis, chain, motif and calibration methods listed in the [API Reference](docs/api-reference.md) |
| `GDSBuilder` | Programmatic build and `incremental_update` — the engine behind `hypertopos build` and `hypertopos sphere ingest` |

</details>

See [Configuration](docs/configuration.md) for the YAML reference and [Container Deployment](docs/container-deployment.md) for running these as one-shot jobs.

## Documentation

| | |
|---|---|
| [Introduction](docs/introduction.md) | The idea and where it stands |
| [Quick Start](docs/quickstart.md) | Install, build, navigate from Python, try a branch, connect an agent |
| [Core Concepts](docs/concepts.md) | Mathematical foundation, objects, calibration epochs, snapshots and branches |
| [Architecture](docs/architecture.md) | Package layers, snapshot sessions, sphere branches, the MCP layer |
| [Configuration](docs/configuration.md) | Sphere builder YAML reference |
| [API Reference](docs/api-reference.md) | Python API |
| [Data Format](docs/data-format.md) | On-disk storage format, including branches |
| [External Chains as Anchor Lines](docs/external-chains-as-anchor-line.md) | Ingest chains found by other systems and investigate them with the same primitives |
| [Container Deployment](docs/container-deployment.md) | Run the CLI as one-shot container jobs |
| [hypertopos on Spark](docs/spark.md) | From a Spark DataFrame of events to per-entity geometry |
| [Benchmarks](docs/benchmarks.md) | Validation results — banking, AML, transportation |
| [When not to use hypertopos](docs/when-not-to-use.md) | The cases where another tool is the better choice |
| [Refutations](docs/refutations.md) | Hypotheses that were tested, failed and are closed |

## Status

Research-stage project. Working code, reproducible benchmarks, active development. API may change.

## License

[Business Source License 1.1](LICENSE.md). You may use hypertopos in production, including on your own data platform; you may not offer it to third parties as a hosted or embedded competing service. Each version becomes Apache 2.0 three years after its release. See LICENSE.md for the exact terms.
