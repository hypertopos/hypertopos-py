# hypertopos on Spark

Point hypertopos at a Spark DataFrame of events (transactions, calls, shipments) and say which column plays which role. hypertopos turns the events into one shape vector per entity on the executors and calibrates it against the whole population. Only the per-entity table reaches the driver; the events stay in Spark. There is no YAML and no sphere path to manage.

In a notebook, `help(find_anomalies)` prints the full parameter list.

## Install

```bash
pip install "hypertopos[spark]"
```

The extra pulls in `pyspark>=3.5,<5`, plus `setuptools` on Python 3.12+ because PySpark 3.5 imports `distutils`. On Databricks, PySpark is already present: `%pip install hypertopos` is enough. hypertopos needs Python 3.12, so on Databricks use Runtime 16 or later, or serverless environment version 3 or later. It is verified on Databricks serverless (a Spark Connect session) and on classic local Spark sessions; on Databricks, classic clusters run the same classic code path.

> [!NOTE]
> `No matching distribution found for hypertopos`, with versions ignored for `Requires-Python >=3.12`, means the compute runs an older Python, not that the package is missing. In a serverless notebook, open the **Environment** side panel and pick environment version 3 or later. In a job, set `environment_version` to 3 or later in the task's environment spec. A job task without an environment spec can still start on an older default version.

> [!TIP]
> PySpark needs a JVM (Java 11 or 17 for Spark 3.5). Locally, set `PYSPARK_PYTHON` to the interpreter that has hypertopos installed. Otherwise the Python workers start from a different environment.

## Try it on synthetic data

`hypertopos.datasets.synthetic_aml` generates a labelled payments dataset (retail and business accounts, with fan-out, fan-in, cycle, scatter-gather, structuring and pass-through laundering patterns). It is deterministic per seed and needs no download:

```python
from hypertopos.datasets import synthetic_aml
from hypertopos.spark import explain, find_anomalies

data = synthetic_aml(n_accounts=5_000, seed=1)
tx = spark.createDataFrame(data.transactions.to_pandas())
accounts = spark.createDataFrame(data.accounts.to_pandas())
events = tx.join(accounts.select("account", "segment"), tx.from_account == accounts.account)

result = find_anomalies(events, entity="from_account", counterparty="to_account",
                        amount="amount", time="ts", group_by="segment", score_per_group=True)
result.orderBy("anomaly_score", ascending=False).show(10, truncate=False)
explain(result, top_n=3).show(15, truncate=False)
```

`data.accounts` carries the labels (`is_laundering_account`, `typology`), so you can check which flagged accounts were laundering, and compare with other detectors on the same data. The [quickstart notebook](examples/spark-quickstart.ipynb) runs this flow end to end: find, compare with the labels, explain, score a later period and hand the result to an agent.

## Find anomalies

```python
from hypertopos.spark import find_anomalies

result = find_anomalies(
    spark.table("main.aml.transactions"),
    entity="from_account",
    counterparty="to_account",
    amount="amount",
    time="ts",
)
result.orderBy("anomaly_score", ascending=False).show(5, truncate=False)
```

One row per entity, a key of the `entity` column:

| Column | Meaning |
|---|---|
| `entity` | The entity key, as a string |
| `anomaly_score` | The calibrated evidence score — the same score the sphere builder gives continuous anchor patterns; higher = more unusual. Rank by it. It averages the entity's population ranks on its axes (see [Score axes](#score-axes)) |
| `is_anomaly` | `true` when `p_value` is at most `1 − percentile/100` (99 by default): the alarm budget — at most 1 % of the population is flagged; each later row is flagged with probability at most α while the population does not move (a marginal per-row guarantee; the batch share is random around α, not capped; `check_alerts` / `calibration_status` test the batch) |
| `p_value` | Conformal p-value of `anomaly_score`: the share of the calibration population scoring at least as high (0.01 means 1 % score as high or higher) |
| `score_rank_pct` | Rank of `anomaly_score` in the population, 0–100 |
| `delta_norm` | Distance from the (group's) centre, in standard deviations across all dimensions — the shape, for reference; it does not decide the flag |
| `top_reasons` | Up to three `{dim, delta, pct_of_total}`: the dimensions that drive `anomaly_score` most, with the signed deviation and each one's share in percent of the Mahalanobis part of the score — the same Shapley split of the Mahalanobis evidence that `explain_anomaly` reports on a sphere, so dimensions that move together share the deviation they make together, and a dimension can lead with a moderate `delta`. Empty for an entity exactly at the centre of the score |

A verdict reads the same here as on a sphere and through MCP. A Spark result is always calibrated: `is_anomaly` is the p-value rule (`p_value` inside the alarm budget), never a distance against θ, so `delta_norm` is the shape for reference only. Whether that rule still holds on a later batch is what [`calibration_status`](#is-the-calibration-still-valid) reports, in the words of the sphere's `calibration_state` and the MCP `calibration` object: `status`, `guarantee`, `calibrated_at`, and a `reason` when a batch is `untested`. A sphere built from a result keeps the calibration's fit time, so its `calibration_state` reports the same `calibrated_at`. A dimension's share of the evidence is `pct_of_total`, in percent, wherever it appears.

`find_anomalies` scores the fitted table with its in-sample p-values (`FrozenCalibration.score(table, members=True)`), reproducing the values a sphere build would store. `score` for new data uses `members=False`: on smaller calibrations (up to about 2,000 entities per dimension) the alarm budget is kept via out-of-fold scores; on larger ones the in-sample calibration is used because the difference is within noise at that scale. `score` treats every row as a new entity, also when it rescores the calibration's own events: without `current` (`score_axes=("mahal",)`) `anomaly_score`, `score_rank_pct` and the reasons repeat the `find_anomalies` values, while `p_value` and `is_anomaly` can differ slightly.

`top_reasons` is an `array<struct>`, so it works in `display`, in SQL (`top_reasons[0].dim`) and when written to Delta:

```python
result.write.mode("overwrite").saveAsTable("main.aml.entity_anomalies")
```

### Score axes

`anomaly_score` is the mean of the entity's population ranks on its axes, set with `score_axes`:

- **`mahal`** — how rare the entity's combination of dimensions is: a shrunk-covariance Mahalanobis distance on rank-Gaussian coordinates of the dimensions. Always on.
- **`current`** — how unusually the entity's activity changed over the period. The events are split into two calendar halves at the middle day of the whole window (the time role decides the halves); each entity gets a state per half (out and in event counts, the sum of `log1p(amount)` on each side, all events) and moves from the first state to the second. `current` is how far that move is from the average move of the 50 entities whose first-half state is nearest to its own. An entity with no event in one of the halves has no `current` and is scored on `mahal` alone. Needs `time`.

The default is `("mahal", "current")` when `time` is given, and `mahal` alone without `time` or with `score_per_group=True`. `current` costs about a fifth more time per call (the half states and the velocity field); pass `score_axes=("mahal",)` to leave it out. `current` needs events on both sides of the window's middle day, so on a one-day window (a daily calibration) it changes no p-value, rank or flag; pass `score_axes=("mahal",)` there to save its cost. `current` helps when the entities you look for change their activity over the window (an account that turns busy, goes quiet or changes counterparties); when the unusual entities do not shift between the two halves, it only adds noise to the ranking, so leave it out. With `score_per_group=True`, `current` is opt-in: `score_axes=("mahal", "current")` gives each group's reference its own velocity field, fitted on that group's entities, and groups too small for their own reference are pooled: the pool gets its own reference and velocity field when it is large enough, otherwise its entities are scored against the population's, `current` included. Each group's halves are split at the middle day of that group's own events (for a pool with its own reference, of its entities' events), as a sphere build splits them; entities scored against the population keep the middle day of the whole window. Under the default, a `time` column that holds no values raises `ValueError`, as it does with an explicit `current`. With `current`, `anomaly_score`, `p_value`, `score_rank_pct` and `is_anomaly` equal those of a sphere built by the file-based builder from the same events with an event pattern (an anchor pattern on the same dimensions with `score_axes: [mahal, current]`). The half states count a self-transfer as an out and an in event, as a build does; an event without a counterparty counts as an out event, and an event without a time is in neither half. The half-state columns (`first_half_n_out` … `second_half_n`) are kept in the entity table. The per-entity work runs on the executors: the halves are placed from the first and last event the dimension aggregation already returns, and the half states come from a second aggregation over the events (with `score_per_group`, the same aggregation also splits each group's entities at their group's middle day, kept as `group_first_half_n_out` … `group_second_half_n` with each entity's `first_event` / `last_event`). Both aggregations read the events, so persist or write an input that is not the same on every read (an unseeded `sample`, a table appended to meanwhile) first. The half-state amount sums are exact, so they do not depend on how Spark partitions the events.

`score` scores new entities on `mahal` alone, also against a calibration with `current`, and calibrates them against the population's scores without `current`, so each row in the scored batch is flagged with probability at most α, as without `current`. Rescoring a calibration's own events with `score` then gives a different `anomaly_score` than `find_anomalies`, which scores its members on both axes. `calibration_status` names both in its result: `score_axes` (`["mahal"]`, the axes of the scored batch) and `calibration_axes` (the axes of the result's own scores).

```python
result = find_anomalies(events, entity="from_account", counterparty="to_account",
                        amount="amount", time="ts", score_axes=("mahal",))  # without current
```

### Why an entity stands out

`explain` turns a result into one row per entity and dimension, for the highest-scoring entities or the ones you name:

```python
from hypertopos.spark import explain

explain(result, top_n=20).show(truncate=False)
explain(result, entities=["ACC-1029", "ACC-4471"], dims=["amount_sum_out", "n_distinct_out"])
```

| Column | Meaning |
|---|---|
| `entity`, `dim` | The entity and one of its dimensions |
| `value` | The entity's value of the dimension as the score uses it (log-scaled where the dimension is; shares and spreads after the small-count adjustment) |
| `mu`, `sigma` | The population mean and standard deviation it is compared with (its group's, with `group_by`) |
| `delta` | `(value − mu) / sigma`: the signed deviation in standard deviations |
| `pct_of_total` | The dimension's share of the Mahalanobis part of `anomaly_score`, in percent (`explain_anomaly` gives the same share as a fraction); an entity's rows sum to 100. The `current` axis has no per-dimension split |
| `direction` | `above`, `below` or `at` the mean |

The first three rows of an entity are its `top_reasons`. `explain` runs on the driver over the cached calibration; it needs the result DataFrame itself, because renaming or selecting away the `entity` column drops the metadata that points to the calibration.

`explain` divides the `mahal` part of the score over dimensions; `axis_evidence` says how large that part is next to `current`, one row per entity:

```python
from hypertopos.spark import axis_evidence

axis_evidence(result, top_n=20).show()
```

| Column | Meaning |
|---|---|
| `entity`, `p_value`, `is_anomaly` | As in the result |
| `bits` | The entity's evidence, `-log2 p_value` |
| `bits_mahal` | The part from how far its values lie from the population: the part `explain` divides over dimensions |
| `bits_current` | The part from how unusually its activity changed between the two halves of the period; null without the `current` axis (see [Score axes](#score-axes)), when `bits_mahal` equals `bits` |

A flagged entity with most of its bits on `current` stands out because it changed, not because its values are extreme, so its `explain` rows tell only part of the story. It takes the same `entities`, `top_n` and, for a `score` result, `events` arguments as `explain`.

### Where a value sits in the population

`top_reasons` and `explain` say which dimensions carry an entity's score. To ask the opposite question — which entities sit at a given place on dimensions you name — add the population rank of every dimension to the result:

```python
result = find_anomalies(events, entity="from_account", counterparty="to_account",
                        amount="amount", time="ts", dimension_ranks=True)

# many counterparties, small amounts
result.where("dimension_rank_pct['n_distinct_out'] >= 99 AND dimension_rank_pct['amount_mean_out'] <= 20")
```

`dimension_rank_pct` is a map from dimension name to a number between 0 and 100: the share of the population whose value of that dimension is below the entity's. Read it this way:

- It is read from distributions kept in the calibration, so it needs no second pass over the events.
- With `score_per_group=True` the rank is within the entity's own group (or the pool, or the whole population, as `calibration_scope` says), which answers "is this high for entities like this one".
- Tied values share the middle of their range: where most entities have the same value of a dimension (see `tied_dimensions` in the calibration card), they all rank near the middle and any other value ranks at an end.
- The rank is of the value as measured. The score itself uses the shares and spreads (`round_amount_share`, `top_counterparty_share_out`, `in_out_ratio`, `amount_std_*`, `iet_std`, `hour_share_night`, `weekend_share`) after a small-count adjustment, which pulls an entity with few events toward the population mean; the rank ignores that adjustment, so entities with the same measured share have the same rank whatever their event counts. `explain` shows the adjusted value.
- A calibration saved by an earlier version does not hold the measured values' distribution: `dimension_ranks=True` and `evidence_record` on it raise and ask to recalibrate.
- From Python, `sphere_of(result).calibration().dimension_rank_pct(table, scores.score_delta)` gives the same ranks for an entity table and its `calibration().score(table)`.
- `score(new_events, like=result, dimension_ranks=True)` gives the rank of new entities' values in the calibrated population, not among themselves.
- The column is off by default; it adds one number per entity and dimension to the result.

### One record per entity

`evidence_record(result)` puts everything behind an entity's verdict in one row, so a case can be read, stored and audited without joining four outputs:

```python
from hypertopos.spark import evidence_record

records = evidence_record(result, top_n=20)          # or entities=[...]
records.write.mode("append").saveAsTable("main.aml.case_records")
```

| Columns | What they hold |
|---|---|
| `entity`, `p_value`, `is_anomaly`, `anomaly_score` | The verdict, exactly as the result holds it; with `group_by` also the group column and `calibration_scope` |
| `bits`, `bits_mahal`, `bits_current` | The evidence and its split between extreme values and changed activity (as `axis_evidence`) |
| `reasons` | The result's `top_reasons`, each with the entity's measured `value` of the dimension (log-scaled where the dimension is) and its `rank_pct` in the population that scored it (for shares and spreads `explain` shows the adjusted value the score uses; the record shows the measured one) |
| `notes` | What limits this entity's evidence: `no_incoming_events` (no event names it as the counterparty, so every incoming count, sum, mean and extreme is 0), `tied_dimension:<dim>` (a reason rests on a dimension where one value holds at least 95 % of the entities), `reference_cannot_flag` (the population that scored it is too small for any of its entities to reach the threshold), `scope_pooled` / `scope_global` (with `score_per_group`, scored against the pool of small groups or the whole population); with `range_notes=True` also `at_population_maximum:<dim>` (the value of that dimension is above every other value of the population that scored the entity, where the score stops growing; a top value shared by several entities is not marked) |
| `reference_size`, `percentile`, `score_axes`, `window_days` | The population and the rule the verdict was made with |
| `calibration`, `hypertopos_version` | The calibration's fingerprint (the one `sphere_of(result)` shows) and the library version that wrote the record |

It runs on the driver over the saved calibration, like `explain`, and reads the verdict from the result instead of recomputing it. It reads the result once. For a `score` result pass the events it scored, `evidence_record(scored, events=new_events)`: the dimensions of the selected entities are recomputed from their events, and a scored frame that is not persisted or written to a table is itself recomputed by that one read. The record does not say whether the calibration still held when a batch was scored; keep the `calibration_status` of that batch next to it (see the monitoring table below).

### The calibration behind a result

`sphere_of(result)` returns the handle to what a result rests on, without a path to type:

```python
from hypertopos.spark import sphere_of

sphere = sphere_of(result)
sphere.path                                   # where the entity table and calibration are kept
sphere.geometry()                             # pyarrow table: every dimension's value and delta, plus the scores
sphere.to_delta(spark, "main.aml.entity_geometry")   # the same table, written with saveAsTable
```

#### What the calibration can and cannot see

`calibration_card(result)` (or of a `Sphere`) reads the saved calibration on the driver and states the limits of its evidence, before anyone reads the flags:

```python
from hypertopos.spark import calibration_card

card = calibration_card(result)
card["can_flag"], card["p_floor"], card["tied_dimensions"]
```

| Key | Meaning |
|---|---|
| `entities`, `flagged` | Rows the calibration was fitted on, and how many of them are flagged |
| `percentile`, `alpha` | The flag rule: an entity is flagged when its `p_value` is at most `alpha = 1 - percentile / 100` |
| `p_floor`, `can_flag` | The smallest p-value a fitted entity can get, `2 / (n + 1)` (it counts itself in the reference), and whether it reaches `alpha`: a population smaller than `2 / alpha - 1` entities can never flag a fitted entity |
| `tied_dimensions` | `{dim: share}` for dimensions where one value holds at least 95 % of the entities (a share that is almost always 0, a count that is almost always 1). On such a dimension any other value is an extreme deviation by itself, so check whether a flag rests on it (`explain`) before acting |
| `flag_drivers` | `{dim: share}` of the flagged entities whose largest reason is that dimension, largest first: what the flags of this calibration are mostly about. The reasons split the `mahal` part of the evidence, so with the `current` axis check `axis_evidence` for how much of a flag that part is. When one or two dimensions lead most flags and the evidence is mostly `mahal`, the result is close to a ranking on those dimensions; if such a dimension is also in `tied_dimensions`, or is a near-copy of another one, consider calibrating without it (`dims=[...]`) and compare who is flagged |
| `one_sided` | When the entity table has `n_in` (as with the default dimensions with a counterparty): `{no_incoming_events: {entities, flagged}}`, the entities no event names as the counterparty and how many of them are flagged. Every incoming count, sum, mean and extreme is 0 for such an entity, which can be enough for a flag. Whether that is a finding depends on the data (when the counterparty is a merchant, no entity has incoming events), so report these flags separately |
| `score_axes`, `window_days` | The axes of `anomaly_score` and the calendar days the calibration covers |
| `groups` | With `group_by`: per group its `entities`, `scored_by` (`group`: its own reference, with `score_per_group`; `global`: the population's), `reference_size`, `p_floor` and `can_flag` |
| `pooled_groups` | Groups too small for their own statistics, calibrated together as one pool |

It needs no Spark action and changes no score.

### Hand the result to an agent

The same calibration becomes a navigable sphere for the [hypertopos MCP server](https://github.com/hypertopos/hypertopos-mcp), so an agent can investigate the entities `find_anomalies` flagged. The agent then sees the same scores, flags, ranks and p-values.

```python
sphere.lance_path()     # builds the sphere on first use, then reuses it
sphere.mcp_config()     # {"command": ..., "args": ["-m", "hypertopos_mcp.main"], "env": {"HYPERTOPOS_SPHERE_PATH": ...}}
sphere.serve()          # runs the MCP server on it over stdio (needs pip install hypertopos-mcp)
```

Put `mcp_config()` under `mcpServers` in an MCP client's configuration, or call `open_sphere(path=...)` with `lance_path()` from an agent that already runs the server. In the sphere, each dimension is labelled `t:<dimension>`, and with `group_by` the pattern is grouped by `calibration_group` (the group, or `(small groups)` for pooled ones).

### Score new data without recalibrating

`score` measures new events against the population a result was calibrated on, for example today's transactions against yesterday's. **Calibrate on a window of the same length as the one you score**: the counts, sums, distinct counterparties and active days of an entity grow with the window, so a day scored against a quarter flags almost everyone (a window a third shorter than its calibration already flags over 20 %).

```python
from hypertopos.spark import score

today = score(spark.table("main.aml.transactions_today"), like=result)
today.where("is_anomaly").write.mode("append").saveAsTable("main.aml.daily_alerts")
```

It returns the same columns as `find_anomalies`. The aggregation and the scoring both run on the executors, and only the calibration travels with the tasks (the per-dimension statistics plus the frozen score reference), so the new data never reaches the driver. Nothing is recalibrated: `anomaly_score`, `p_value` and `score_rank_pct` place each entity within the original population. With `group_by`, an entity whose group did not exist at calibration time is scored against the whole population, with `calibration_scope` set to `global`. `like` accepts the result or its `sphere_of(result)`. To see why a scored entity stands out, pass the events it was scored on: `explain(today, events=new_events)`. Its entities are not in the calibration, so `explain` recomputes their dimensions from their own events, on the executors, and compares them with the frozen population.

#### In a scheduled job

A daily job runs in a new process, so the result of the calibration run is gone. Keep the calibration on persistent storage and score against it by its path:

```python
# Whenever the baseline should move: calibrate on a reference window of the same length
# as the one you score — here yesterday, for scoring today.
reference = spark.table("main.aml.transactions").where("ts >= '2026-10-28' AND ts < '2026-10-29'")
result = find_anomalies(reference, entity="from_account", counterparty="to_account",
                        amount="amount", time="ts", sphere_root="/Volumes/main/aml/hypertopos")
calibration_path = str(sphere_of(result).path)    # keep it, e.g. as a job parameter

# Every day: score the new events against that baseline and append the alerts.
today = score(spark.table("main.aml.transactions_today"), like=sphere_of(calibration_path))
today.where("is_anomaly").write.mode("append").saveAsTable("main.aml.daily_alerts")
```

The baseline stays the same until you run the calibration again, so the scores stay comparable. Keep the two windows the same length: a daily job scores one day against a one-day calibration (yesterday, or the same weekday a week earlier when weekdays differ), a monthly job scores a fixed number of days against the same number. On a Databricks Volume, the entity table and the calibration are written as plain files, which a Volume accepts.

#### Is the calibration still valid?

A frozen baseline gives each new row a flag probability at most α only while new data comes from the population it was calibrated on. `calibration_status` tests that on a scored batch:

```python
from hypertopos.spark import calibration_status, score

today = score(new_events, like=result, dimensions=True).persist()
status = calibration_status(today, like=result)
status["status"], status["drifted_dimensions"]
```

Pass every scored row, not the alerts or another subset: the tests compare the whole batch with the whole population, so a filtered frame reads as drift. `dimensions=True` adds three columns: `dimension_values`, the values each entity was scored on, in `sphere_of(result).calibration().dims` order, and `first_event` / `last_event`, the time of the entity's first and last event in epoch seconds (UTC; a `timestamp_ntz` column is its wall clock read as UTC). Without it `score` returns exactly the columns above. `calibration_status` runs one Spark action over the scored frame: the executors count, and only the counts reach the driver. Persist or write the scored frame first, or that action computes the scoring again. Serverless compute on an older client environment refuses `persist` (`CACHE_REQUIRES_NEWER_CLIENT_ON_SERVERLESS_GC`); write the scored frame to a table there and read it back, as the recipe below does.

It runs two tests, with a combined false-alarm rate of about 2.5 % when nothing has changed:

- the batch's `p_value` against uniform (a Kolmogorov-Smirnov test, `p_distribution`), which catches a shift of the joint score;
- each dimension against the calibrated population's distribution of that dimension (`p_dimensions`, one Kolmogorov-Smirnov test per dimension with a Bonferroni correction), which names the dimensions that moved in `drifted_dimensions`. Tied values, such as a dimension that is mostly zero, are compared correctly.

The sphere path runs the same two tests on rows ingested after a calibration: `check_alerts` reports them as `population_drift`. Both tests account for the calibration itself being a sample, so a small calibration does not raise false alarms. The result also reports `rows`, `flagged`, `alarm_rate`, `expected_alarm_rate` (1 − `percentile` / 100) and `p_flag_count`, the tail probability of that many flags under the frozen calibration (beta-binomial). That last test is reported for reference and does not set `status`.

It also checks the length of the scored window. `window_days` is the batch's calendar span, from its first to its last event, in whole days rounded up (at least 1); `calibration_window_days` is the same span of the events the calibration was fitted on, stored with the calibration. When the scored window is not between 95 % and 100 % of the calibration window's length, `status` is `window_mismatch` with an `advice` naming both windows: calibrate on a window of the same length as the scored one. Window lengths matter more than they look: a window 10 % shorter than its calibration already doubles the alarm rate, and a 5 % longer one quadruples it. Use fixed-length windows (e.g. 28 or 30 days), not calendar months: February against January is 28 / 31 = 0.90 and fails. The tests above are still computed and reported. A calibration saved before this check existed has `calibration_window_days` `None` and skips it until you calibrate again.

The result reads in the same words as the sphere's `calibration_state` and the MCP `calibration` object. `status` is `ok`, `drift` (recalibrate with `find_anomalies` on a recent reference window), `window_mismatch`, or `untested` when nothing could be tested; the p-values are then `None` and `reason` says why: `too_few_rows` (under 100 rows) or `scored_with_population` (with `score_per_group`, every row was scored against the whole population, for example after the group values were recoded). `reason` appears only on an `untested` status. When more than one applies, `untested` comes first, then `window_mismatch`, then `drift`. `guarantee` is `marginal` (each entity is flagged with probability at most the budget while the population holds) or `none` under `drift` and whenever the window does not match, also on an `untested` batch, which then carries the window `advice` too. Example: 50 rows scored on a 1-day window against a 30-day calibration give `status` `untested`, `reason` `too_few_rows`, `guarantee` `none`. `calibrated_at` is when the calibration was fitted (ISO 8601, UTC; `None` for a calibration saved without it).

With `group_by` the result adds `groups`, one entry per group: `scope`, `rows`, `flagged`, `alarm_rate`, `p_distribution`, `p_dimensions`, `drifted_dimensions`, `p_flag_count`, `status` (`ok`, `drift` or `untested`, with `reason` when untested) and `guarantee`. Small groups calibrated together appear once, under `"(small groups)"`. What is tested depends on where the scores came from:

- `group_by` alone: every entity is scored against the whole population, so the two tests run on the whole batch, exactly as without groups, also on the entities of a group unseen at calibration (a new or renamed group value does not change the status). Each group's entry reports its rows and flags with `status` `untested` and `reason` `scored_with_population`, its `guarantee` follows the population test (`none` under a batch `drift`), and `drifted_groups` is `None`. Testing a group against the population would raise false alarms, because a group is not distributed like the whole population.
- `score_per_group=True`: each group with its own reference is tested on its own rows against that reference, and the small groups calibrated together are tested as one group. `drifted_groups` lists the groups that moved. A Bonferroni correction over the tested groups keeps the combined false-alarm rate at about 2.5 %. The top-level `p_distribution` and `p_dimensions` are the smallest group p-values times the number of tested groups (at most 1), so the thresholds above still apply. `p_flag_count` is reported per group only. A group with fewer than 100 rows in the batch is `untested` with `reason` `too_few_rows` and is left out of the tests. The top-level `status` is `untested` (`too_few_rows`) when no group with its own reference reaches 100 rows. A drifting group's `guarantee` is `none`; so is every group's when the window does not match, also on an `untested` batch.
- With `score_per_group`, entities scored against the population (a group unseen at calibration, a pool too small for its own reference) have `scope` `global`. They are counted in `rows` and `flagged` but are `untested` with `reason` `scored_with_population`: they are a part of the population, whose distribution is not theirs. If the group values were recoded since the calibration, every entity is such an entity and the top-level status is `untested` with `reason` `scored_with_population`: check `groups` for scope `global`.

The scored frame must keep the group column. A `find_anomalies` result has no `dimension_values`, and its p-values rank the calibrated entities themselves, so `calibration_status` raises `ValueError` for it, as for a scored frame without `dimension_values`, `first_event`, `last_event` or the group column.

#### Keep the checks in a table

In the scheduled job, append each run's status to a Delta table: one row for the batch, plus one row per group with `group_by`. The table then shows when the calibration started to drift, and in which group.

```python
from datetime import date

from hypertopos.spark import calibration_status, score, sphere_of

like = sphere_of(calibration_path)
scored = score(spark.table("main.aml.transactions_today"), like=like, dimensions=True)
scored.write.mode("overwrite").saveAsTable("main.aml.scored_today")  # score once
today = spark.table("main.aml.scored_today")
today.where("is_anomaly").write.mode("append").saveAsTable("main.aml.daily_alerts")
status = calibration_status(today, like=like)

FIELDS = ("status", "reason", "guarantee", "rows", "flagged", "alarm_rate", "p_distribution",
          "p_flag_count", "drifted_dimensions")
SCHEMA = ("run_date date, group_value string, scope string, calibrated_at string, status string, "
          "reason string, guarantee string, rows long, flagged long, alarm_rate double, "
          "p_distribution double, p_flag_count double, drifted_dimensions array<string>")
run = date.today()
at = status["calibrated_at"]
rows = [(run, None, "batch", at, *(status.get(f) for f in FIELDS))]
rows += [(run, g, e["scope"], at, *(e.get(f) for f in FIELDS))
         for g, e in (status.get("groups") or {}).items()]
spark.createDataFrame(rows, SCHEMA).write.mode("append").saveAsTable("main.aml.calibration_checks")
```

`status` on the batch row is `ok`, `drift`, `window_mismatch` or `untested`; a group row's is `ok`, `drift` or `untested`, and `reason` is filled only on an `untested` row. A run whose batch row has `guarantee` `none` (`drift`, `window_mismatch`, or an `untested` batch on a mismatched window, which carries the window `advice`) is the signal to recalibrate on a recent window, of the same length as the scored one; `calibrated_at` shows which calibration each run was judged against. The fields that do not apply are null: the p-values of an `untested` batch, `p_flag_count` on the batch row with `score_per_group=True`, and the p-values and `p_flag_count` of an `untested` group (every group row with `group_by` alone). `scope` is the reference `calibration_scope` names for the group's rows.

#### Keep the scored entities too

The checks table says when the calibration moved. To see when an *entity* moved, append every run's scored rows as well, with the run date and the calibration they were judged against:

```python
from pyspark.sql import functions as F

history = (today.select("entity", "p_value", "is_anomaly", "anomaly_score", "top_reasons")
           .withColumn("run_date", F.lit(run))
           .withColumn("calibration", F.lit(like.fingerprint)))
history.write.mode("append").saveAsTable("main.aml.entity_history")
```

Since when is an entity flagged, and how often:

```sql
SELECT entity, MIN(run_date) AS first_flagged, MAX(run_date) AS last_flagged,
       COUNT(*) AS runs_flagged
FROM main.aml.entity_history WHERE is_anomaly GROUP BY entity
```

Who is flagged in a run without having been flagged in the run before:

```sql
SELECT entity, run_date FROM (
  SELECT *, LAG(is_anomaly) OVER (PARTITION BY entity ORDER BY run_date) AS flagged_before
  FROM main.aml.entity_history)
WHERE is_anomaly AND NOT COALESCE(flagged_before, false)
```

What an entity looked like on a past date is a filter on `run_date`; join `calibration_checks` on `run_date` to see whether the calibration still held that day. Compare p-values and flags only between runs with the same `calibration`: after a recalibration an entity can change sides because the population it is compared with changed, not because it did. For a case that needs the full evidence, store its `evidence_record` row instead of the five columns above.

#### Score against a population without receiving its entities

A calibration can be handed to another team, workspace or organisation so that they score their own events against your population, without the population's entities:

```python
shared = sphere_of(result).export_reference("/Volumes/main/shared/hypertopos")

# on the other side
from hypertopos.spark import calibration_status, score, sphere_of

like = sphere_of(shared_path)                # str(shared.path), handed over with the directory
scored = score(their_events, like=like, dimensions=True)
calibration_status(scored, like=like)     # do their entities look like that population at all?
```

`export_reference(root)` writes the calibration and the aggregation plan to a directory of the same name under `root` and returns that `Sphere`; hand over that directory (`shared.path`). A `root` that already holds this calibration with its entities is refused. Against it `score`, `calibration_status` and `explain(scored, events=...)` work as against the original. `calibration_card`, `evidence_record`, `entities()`, `geometry()` and what is built from them (`lance_path()`, `to_delta()`, `mcp_config()`) need the entity table and say so. Their events must use the same column names as yours, the `group_by` column included: the plan stores the names given to `find_anomalies`. The dimensions are then the same by construction, which is what makes the two populations comparable.

What the copy holds, so that nobody mistakes it for an anonymised dataset: no entity table, no entity keys, no entity states; but each dimension's quantiles, the smallest and largest values included, the sorted scores of the population, and with `group_by` the names and sizes of the groups. It describes the population closely. A `drift` status on the other side means their entities are not distributed like yours, which is usually the first thing worth knowing before any of their flags is read. `root` must not be the directory the calibration itself is kept in, and `find_anomalies` refuses a `sphere_root` under which an export of the same calibration sits.

### What changed between two runs

`compare` joins two results judged against the same calibration and says, per entity, whether it entered or left the flag:

```python
from hypertopos.spark import compare, score

yesterday = score(spark.table("main.aml.transactions_yesterday"), like=result)
today = score(spark.table("main.aml.transactions_today"), like=result)

changes = compare(yesterday, today)
changes.where("transition = 'entered'").orderBy("p_value_current").show()
```

| Column | Meaning |
|---|---|
| `entity` | Every entity present in either result |
| `transition` | `entered` (flagged now, not before), `left`, `stayed_flagged`, `stayed_unflagged`, `appeared` (only in the current result) or `disappeared` (only in the previous one) |
| `p_value_previous`, `p_value_current` | The p-value each result holds; null on the side the entity is absent from |
| `is_anomaly_previous`, `is_anomaly_current` | The flag each result holds |
| `anomaly_score_previous`, `anomaly_score_current` | The score each result holds |

- Both must be `score` results scored `like` the same sphere (a copy made with `export_reference` counts as the same). Results of two calibrations are refused, because their p-values are measured against different populations.
- A `find_anomalies` result is refused too: it holds each entity's verdict inside its own reference, and with the `current` axis on other axes than `score` uses, so the same events would show entities entering and leaving the flag. To compare with the calibration window, score its events first: `score(events, like=result)`.
- Some entities change sides between two ordinary windows by chance, as many as the alarm budget allows: read `entered` as a list to look at, not as a count of incidents.
- It says that a verdict changed, not why. For the reasons of the current run read its `top_reasons` or call `explain`. The dimension whose population rank moved most between the two runs is deliberately not reported: between two ordinary windows an entity's ranks move a lot by themselves, mostly in dimensions built from few events, so the largest movement rarely names what changed.

### Per-group populations

`group_by` names an entity property, such as a segment or a country. With groups, `delta_norm` and the reasons' `delta` are always measured against the entity's own group. Two modes decide what happens to the score and the flag:

**Default (`score_per_group=False`):** the score, `p_value` and `is_anomaly` stay global — every entity is scored against the whole population, so `group_by` does not change who is flagged. Use it when the groups differ in scale but not in kind, so you want group-relative deviations alongside a population-wide flag.

**Per-group (`score_per_group=True`):** each group is scored against its own calibrated reference, so `anomaly_score`, `p_value`, `score_rank_pct` and `is_anomaly` all mean "unusual within this group"; each group has its own budget. Use it when the groups are distinct kinds of entity, each with at least about 1,000 members — groups too small to flag a member (199 at the 99th percentile) are pooled, and entities whose group was not seen at calibration time are scored against the whole population. `calibration_scope` says which reference scored each entity (see below).

```python
find_anomalies(tx, entity="from_account", counterparty="to_account", amount="amount",
               time="ts", group_by="segment", score_per_group=True)
```

An entity takes the most frequent value of the column in its own events, and the smallest one on a tie. An entity whose events have no value in the column goes to the group `"(none)"`. The result gains the `group_by` column and `calibration_scope`: `"group"` when the entity was scored by its own group's reference, `"pooled"` when by the pool's, and `"global"` when by the whole population (a group unseen at calibration, or, with `score_per_group`, a pool too small for its own reference).

### Where the work runs, and the cache

Spark computes the per-entity table on the executors. Only that table, one row per entity, reaches the driver. There hypertopos calibrates the population and scores every entity.

The entity table and its calibration are stored under `sphere_root`. The default is the Spark conf `hypertopos.sphere_root`, then the environment variable `HYPERTOPOS_SPHERE_ROOT`, then the driver's temp directory. A second call on the same input with the same settings reuses it instead of recalibrating:

- **A table or file source** is the same input while it reads the same files. A new Delta version reads new files, so it recalibrates.
- **A DataFrame built in memory** is reused only as the same object. A re-created frame always recalibrates.
- **A plain file rewritten in place under the same name** is not detected. Pass `cache=False` to force a fresh calibration.

The driver temp directory does not survive a cluster restart. Set `sphere_root` to a persistent location, such as a Unity Catalog Volume, to keep calibrations. On serverless compute a custom Spark conf cannot be set, so pass `sphere_root=` or set `HYPERTOPOS_SPHERE_ROOT`.

> [!TIP]
> The driver holds the per-entity table, its calibration and the result. With the `current` axis, `lance_path()` also rebuilds one row per event side from the half states on the driver (about 25 bytes each) while it builds the sphere. With all dimensions, the driver's Python process peaks at about 1.5 GB per million entities, with `mahal` alone or with `current`; the calibration step and the building of the result reach about the same level. The result goes back to Spark in parts, so that step adds little on top. Size the driver at about 2 GB per million entities. `max_entities` (5 million by default) is a row count, not a memory check: it stops a larger run with a clear error before it starts, but a run under it can still run out of driver memory. The limit is the memory of the driver you run on, so compare that estimate with your driver before a large run. Where the driver's memory cannot be set, as on Databricks serverless, it can also differ between runs. Serverless driver containers have been measured from about 8 GB to about 25 GB in one workspace. When the estimate is close to your driver's memory, set `max_entities` lower, or run on a driver with more memory and raise `max_entities` there. `score` sends the calibration with its tasks, about 16 MB per million fitted entities; Spark Connect (as on Databricks serverless) refuses a message above 128 MB, so `score` there works up to about 8 million fitted entities.

### From the command line

The same call runs from the shell on a local Spark session, or as a Databricks Python wheel task (entry point `hypertopos`) on the cluster's session:

```bash
hypertopos spark find-anomalies --input tx.parquet --entity from_account \
    --counterparty to_account --amount amount --time ts --show 20
hypertopos spark find-anomalies --input main.aml.transactions --entity from_account \
    --counterparty to_account --amount amount --time ts --output-table main.aml.entity_anomalies
```

`--input` takes a Parquet or CSV file or directory, a Delta directory, or a table or view name. Exactly one of `--output` (Parquet path), `--output-table` or `--show N` is required. `--score-axes` takes the axes comma-separated (`mahal` or `mahal,current`); unset, it keeps the library default, so pass `--score-axes mahal` to leave `current` out. `hypertopos spark find-anomalies --help` lists every option.

`find-anomalies` prints the path of its calibration (`calibration: ...`). A scheduled job scores each new batch against it with `score`, which adds no recalibration and can append only the flagged entities to an alerts table. Calibrate on a window of the same length as each batch (a day for a daily batch):

```bash
hypertopos spark score --input main.aml.transactions_today \
    --calibration /Volumes/main/aml/hypertopos/1bb767d5fc6a53ec \
    --anomalies-only --append --output-table main.aml.daily_alerts
```

## Column roles

| Role | Required | Meaning | Accepted types |
|---|---|---|---|
| `entity` | yes | Who the event belongs to: account, customer, device | any; cast to string |
| `counterparty` | no | The other side of the event: receiving account, merchant | any; cast to string |
| `amount` | no | Size of the event | numeric |
| `time` | no | When it happened | timestamp, timestamp_ntz, date, or epoch seconds |

Each role you give unlocks a family of dimensions. With only `entity` you get event counts. Adding `counterparty`, `amount` and `time` adds direction, money and rhythm.

## How events become entities

Every event is read from both sides:

- **Out row.** One per event with a non-null entity. The key is the entity and the other side is the counterparty.
- **In row.** One per event whose counterparty is non-null and differs from the entity. The key is the counterparty and the other side is the entity.

The entities are the keys of the `entity` column. A key seen only as a counterparty (an account that only receives, a merchant) gets no row and is not part of the calibrated population: its events count for the entities on the other side. To score those keys, make a second call with the roles swapped (`entity=` the receiving column, `counterparty=` the sending one). A calibration saved by an earlier version still holds such keys in its population: calibrate again with `find_anomalies` (and export the reference again) before scoring against it. An entity that no event names as the counterparty has every incoming count, sum, mean and extreme at 0, which by itself can put it among the flags: `calibration_card` counts such entities under `one_sided`, and `evidence_record` notes them (`no_incoming_events`). Two edge cases:

- An event with a null entity is dropped.
- A self-transfer (entity = counterparty) counts once, as an out row.

## Dimensions

With all four roles, `dims="auto"` gives 23 dimensions. `n_events` is in it only when no counterparty is given: with one, it is `n_out + n_in` and would count the same signal twice.


| Family | Dimension | Definition |
|---|---|---|
| Counts | `n_events` | out + in rows |
| | `n_out`, `n_in` | out rows, in rows |
| | `n_distinct_out` | distinct non-null counterparties of out rows |
| | `n_distinct_in` | distinct senders of in rows |
| Direction | `top_counterparty_share_out` | largest number of out rows to one counterparty / `n_out` (0 when `n_out` = 0) |
| | `in_out_ratio` | `n_in / n_events` |
| Amounts | `amount_sum_out`, `amount_sum_in` | sum of non-null amounts on that side |
| | `amount_mean_out`, `amount_mean_in` | mean of non-null amounts |
| | `amount_std_out`, `amount_std_in` | population std (ddof 0); 0 with fewer than two amounts |
| | `amount_max_out`, `amount_max_in`, `amount_min_out` | max / min of non-null amounts |
| | `round_amount_share` | share of out amounts that are a positive multiple of 100 |
| Rhythm | `active_days` | distinct UTC days with an event |
| | `span_days` | last minus first event time, in days |
| | `iet_mean`, `iet_std` | mean and population std of the gaps between consecutive events, in seconds; 0 with fewer than two gaps |
| | `burst_max_daily` | most events on one UTC day |
| | `hour_share_night` | share of events with UTC hour in [0, 6) |
| | `weekend_share` | share of events on a UTC Saturday or Sunday |

Rules that apply to every dimension:

- **Empty sides give 0.** An entity with no amounts on a side, or no in rows, gets 0 for those dimensions, never null.
- **Few events, little weight.** A share, spread or ratio measured on one or two events is mostly noise: one payment makes the top-counterparty share 100 % by itself. These dimensions are pulled toward the population mean in proportion to how few events they rest on: `(n × value + 3 × mean) / (n + 3)`. Here `n` is `n_out` for `top_counterparty_share_out`, `round_amount_share` and `amount_std_out`; `n_in` for `amount_std_in`; and `n_events` for `in_out_ratio`, `iet_std`, `hour_share_night` and `weekend_share`. These counts are in the entity table even when they are not dimensions. With 30 events the value barely moves; with one it moves three quarters of the way to the mean. `explain` shows the adjusted value.
- **Magnitudes are log-scaled.** Amount sums, means, max, min and std, and the gaps between events, go through `log1p(max(x, 0))` by default, so heavy tails do not dominate the spread. Negative amounts, such as refunds, count as 0. Pass `log_amounts=False` to keep raw values.

### Choosing dimensions

- `dims=[...]` selects by name. The output keeps the catalogue order. An unknown name, or a dimension whose role was not given, fails with a message listing what is available.
- `extra_dims={"name": "<Spark SQL aggregate>"}` adds your own aggregates over the event rows. They can use the columns `key`, `other`, `side` (`"out"` / `"in"`), `amount` and `ts` (epoch seconds), for example `{"big_out": "sum(CASE WHEN side = 'out' AND amount >= 10000 THEN 1 ELSE 0 END)"}`. A name that collides with a built-in dimension is rejected.

## Time

Times are converted to UTC epoch seconds arithmetically, so results do not depend on `spark.sql.session.timeZone`:

| Column type | Read as |
|---|---|
| `timestamp` | the instant it stores |
| `timestamp_ntz` | the wall-clock value, taken as UTC |
| `date` | midnight UTC |
| numeric | epoch seconds |
| string | rejected; cast it first (`F.to_timestamp(...)`) |

> [!TIP]
> If your timestamps are local wall-clock times stored as strings, cast them to `timestamp_ntz`. Days and hours then follow the clock the data was recorded in.

## Limits

- Dimensions are per entity. Pair-level and chain-level patterns (counterparty graphs, chains, motifs) are built by the file-based builder; see [Configuration](configuration.md).
- Each dimension is standardised against the population (mean and standard deviation, with a floor of 0.01 on the deviation) and never clipped, so an entity far beyond the usual range stays far. `delta_norm` treats dimensions as independent (two dimensions that move together each count in it); the anomaly score does not, because it measures distance on rank-Gaussian coordinates with a shrunk covariance. The distance is measured from one centre per population, so a population made of several distinct kinds of entity is described poorly without `group_by`.
- `find_anomalies` calibrates on the data it is given; to measure new data against an earlier calibration, use `score`.
- The smallest `p_value` a fitted entity can get is `2/(n+1)` for a population of n entities (it counts itself in the reference), so at `percentile=99` a population needs about 200 entities before `find_anomalies` can flag anyone. A new row scored with `score` has a floor of `1/(n+1)`.
- The score weighs combinations of dimensions and caps how far any single value counts: a value far beyond everything in the population counts like one just beyond it, and dimensions that move together count as one piece of evidence. An entity that is extreme on one family of dimensions only (every amount a thousand times too large, say) can therefore stay under the threshold. `dimension_rank_pct` (`dimension_ranks=True`) shows which entities sit at the top of a dimension, but a rank does not say by how much: to catch a value that is wildly off, use a range check on the column. `evidence_record(result, range_notes=True)` marks the dimensions where an entity sits at that cap with `at_population_maximum:<dim>`: for such an entity the evidence can understate how extreme it is.
