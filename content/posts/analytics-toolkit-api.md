---
title: Automating AGILE A/B Tests with the Analytics Toolkit API
author: Nikita Podlozhniy
summary: >-
  Pushing experiment data to Analytics Toolkit from a warehouse takes twenty
  lines of Python. The response tells you whether to stop, but not why. What the
  Data API is good for, where it falls short, and how to get the numbers
  yourself.
date: '2026-06-16'
draft: false
format:
  hugo-md:
    output-file: analytics-toolkit-api.md
    html-math-method: katex
    code-fold: true
jupyter: python3
execute:
  enabled: false
  cache: true
tags:
  - ab-testing
  - sequential-testing
  - experimentation-platform
categories:
  - posts
---


<!-- comment it out
<script src="https://cdn.jsdelivr.net/npm/requirejs@2.3.6/require.min.js" integrity="sha384-c9c+LnTbwQ3aujuU7ULEPVvgLs+Fn6fJUvIGTsuu1ZcCf11fiEubah0ttpca4ntM sha384-6V1/AdqZRWk1KAlWbKBlGhN7VG4iE/yAZcO6NZPMF8od0vukrvr0tg4qY6NSrItx" crossorigin="anonymous"></script>
<script src="https://cdn.jsdelivr.net/npm/jquery@3.5.1/dist/jquery.min.js" integrity="sha384-ZvpUoO/+PpLXR1lu4jmpXWu80pZlYUAfxl5NsBMWOEPSjUn/6Z/hRTt8+pR6L4N2" crossorigin="anonymous" data-relocate-top="true"></script>
<script type="application/javascript">define('jquery', [],function() {return window.jQuery;})</script>
-->


---title: "Automating AGILE A/B Tests with the Analytics Toolkit API"author: "Nikita Podlozhniy"summary: "Pushing experiment data to Analytics Toolkit from a warehouse takes twenty lines of Python. The response tells you whether to stop, but not why. What the Data API is good for, where it falls short, and how to get the numbers yourself."date: "2026-06-16"draft: falseformat: hugo-md: output-file: "analytics-toolkit-api.md" html-math-method: katex code-fold: truejupyter: python3execute: enabled: false cache: truetags: - ab-testing - sequential-testing - experimentation-platformcategories: - posts---

## Background

[Analytics Toolkit](https://www.analytics-toolkit.com/) is a statistical platform for A/B testing, best known for **AGILE**, its implementation of group sequential testing.
You design a test with a significance level, power and a minimum effect of interest, and the tool computes the maximum sample size, the number of interim analyses and two sets of boundaries: crossing the upper one stops the test for efficacy, the lower one for futility.
The theory behind it is the same as in [my sequential testing guide](../sequential-testing/).

The tool is solid, the workflow around it was the problem for us.
Every week someone had to query users and conversions per variant from the warehouse and type them into the web interface, test by test.
That's error-prone and it doesn't scale, so I looked into the API.

## Three APIs, three plans

According to the documentation (checked in December 2026) there are three APIs:

| API | What it does | Plan |
|:-----------------------|:-----------------------|:-----------------------|
| [Data API](https://www.analytics-toolkit.com/learning-center/how-to/custom-api-ab-test-data/) | Pushes data into an existing AGILE test and returns the decision | Agency, Enterprise |
| [Setup API](https://www.analytics-toolkit.com/learning-center/how-to/ab-test-setup-api/) | Creates tests programmatically | Enterprise |
| [Reporting API](https://www.analytics-toolkit.com/learning-center/how-to/ab-test-reporting-api/) | Returns the statistics: lift, p-value, confidence interval, boundaries | Enterprise |

This post is about the Data API, the one available on the Agency plan, which was ours.
The endpoint and an authentication hash are shared by the whole account, you find them under *Account \> Sources & APIs*.
Each test also has its own ID, and it accepts data from the API only if "Analytics Toolkit API" was chosen as its data source when the test was created.

## Pushing the data

The full request reference is available inside the account.
This is the minimal version that worked for us, for a conversion metric with any number of arms, where arm 0 is the control:

``` python
import json
import os

import requests

ENDPOINT = os.environ["ATK_ENDPOINT"]  # Account > Sources & APIs
AUTH = os.environ["ATK_AUTH"]  # keep the hash out of the notebook

STATUS = {
    "ContinueSampling": "the statistic is within the bounds, sampling should continue",
    "StopEfficacy": "the test has stopped for efficacy",
    "StopFutility": "the test has stopped for futility",
    "PendingAction": "the futility boundary was crossed, user should be prompted to decide what happens with the test",
    "StopMaxStages": "the test was stopped due to reaching the maximum allowed number of stages",
}


def push_test_data(test_id: int, users: list[int], conversions: list[int]) -> dict:
    """Send users (ss) and conversions (e) per arm, arm 0 is the control."""
    test_data = {
        **{f"ss{arm}": n for arm, n in enumerate(users)},
        **{f"e{arm}": x for arm, x in enumerate(conversions)},
    }
    payload = {
        "auth": AUTH,
        "testId": test_id,
        "dataType": 1,  # 1 for binomial, 2 for continuous
        "cumulative": 1,  # how the batch combines with the stored data, see the reference
        "testData": json.dumps(test_data),
    }
    response = requests.post(ENDPOINT, data=payload, timeout=30).json()

    if response.get("dataEntry") != "Success":
        raise RuntimeError(response.get("msg", response))
    if response.get("testWarning"):
        print(f"Warning: {response['testWarning']}")  # e.g. sample ratio mismatch

    print(f"{response['dataEntryMsg']} {response['testResult']}: {STATUS[response['testResult']]}")
    return response
```

And here is everything that comes back, from a real call to a test that had just crossed the futility boundary:

``` python
{'dataEntry': 'Success',
 'dataEntryMsg': 'Data for test NNNNN, batch 7 stored successfully.',
 'statCalc': 'Success',
 'testResult': 'StopFutility',
 'testWarning': ''}
```

Once a test has ended, any further push is rejected:

``` python
{'error': 'A005',
 'msg': 'Invalid Test: The selected test has already ended. No further data will be accepted.'}
```

Note the word *batch* in the message.
In a group sequential design every data entry is an interim analysis, so the push has to follow the analysis schedule of the design, say weekly, and not the refresh schedule of your dashboard.

## Where it works well

**Removing manual data entry.** A scheduled job that queries the warehouse and pushes the cumulative numbers per arm is twenty lines of code, and it removes the copy-paste errors along with the chore.

**Alerting on decisions.** The response is a decision, so it maps naturally to a notification: post to Slack when the status changes from `ContinueSampling` to anything else.
`PendingAction` deserves a special mention, it appears when a non-binding futility boundary is crossed: the data says the effect is unlikely to show up, but stopping is a business decision, a human should look.

**A single source of truth.** The decision is made by the same engine with the same design for every test, and the account keeps a log of the recent calls and their outcomes, which is handy when someone asks why a test was stopped.

**A free sanity check.** `testWarning` flags problems such as a sample ratio mismatch on every push.

## Where it falls short

**It returns a verdict, not numbers.** No p-value, no effect estimate, no confidence interval, no boundaries.
The dashboard can say "keep going", but it can't say how close the test is to a boundary, and the first question after "it's a winner" is always "by how much?", and that number is not in the response.
The statistics are available from the Reporting API, on the Enterprise plan.

**Every test is designed by hand.** Without the Setup API, each experiment still has to be created in the interface, and for every new design, a new metric or a different number of arms, the configuration has to be figured out and checked again.
For us that was the deal breaker: once a test is set up manually anyway, copying the numbers from the interface takes a minute, and automating only the data entry saves little.

**It's a black box for the rest of the stack.** The decision can't be reproduced in your own reports, and nothing in your warehouse knows the boundaries a test is being judged against.

So if a decision is all you need, the Data API does the job.
If your dashboards need the numbers, either go for the Enterprise plan or compute them yourself, which is less work than it sounds.

## Getting the numbers yourself

The design behind AGILE is a group sequential test with error spending functions for both errors, the type I error for the efficacy boundary and the type II error for the futility one, as described in [the AGILE white paper](https://www.analytics-toolkit.com/pdf/Efficient_AB_Testing_in_Conversion_Rate_Optimization_-_The_AGILE_Statistical_Method_2017.pdf).
The same kind of design is available in [seqabpy](https://github.com/NPodlozhniy/seqabpy), the Python library that came out of my sequential testing research.
The exact spending functions in your account may differ, so take the boundaries from the test's design screen when you want to match a specific test, the point here is how little code the numbers take.

``` python
#!pip install seqabpy
from seqabpy import gatsby
```

<details class="code-fold">
<summary>Imports</summary>

``` python
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import norm
```

</details>

### The design

A typical setup: a one-sided test at $\alpha = 0.05$ with 80% power to detect a 10% relative lift on a 10% conversion rate, with five weekly analyses.
`calculate_sequential_bounds` returns the futility and efficacy boundaries on the z-scale:

``` python
ALPHA, BETA = 0.05, 0.20
N_ANALYSES = 5
information = np.linspace(1 / N_ANALYSES, 1, N_ANALYSES)

futility, efficacy = gatsby.calculate_sequential_bounds(information, alpha=ALPHA, beta=BETA)

pd.DataFrame(
    {"information": information, "futility": futility, "efficacy": efficacy},
    index=pd.Index(range(1, N_ANALYSES + 1), name="analysis"),
).round(3)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>

|          | information | futility | efficacy |
|----------|-------------|----------|----------|
| analysis |             |          |          |
| 1        | 0.2         | -1.431   | 4.229    |
| 2        | 0.4         | -0.027   | 2.888    |
| 3        | 0.6         | 0.721    | 2.298    |
| 4        | 0.8         | 1.247    | 1.962    |
| 5        | 1.0         | 1.740    | 1.740    |

</div>

### Where the sample size comes from

The boundaries are on the z-scale, so they don't depend on the metric, the sample size does.
The link between the two is the **drift**.

With $n$ users per arm and a true difference $\delta = p_B - p_A$, the z-statistic is approximately normal with unit variance and mean

$$E[Z] = \frac{\delta}{\sqrt{\sigma_A^2 / n + \sigma_B^2 / n}} = \frac{\delta \sqrt{n}}{\sqrt{\sigma_A^2 + \sigma_B^2}}, \qquad \sigma^2 = p (1 - p)$$

So the mean grows with the square root of the sample.
If $N$ is the maximum sample size per arm and $t_k = n_k / N$ is the information fraction at look $k$, then under the alternative

$$Z_k \sim N(\eta \sqrt{t_k}, 1), \qquad \eta = \frac{\delta \sqrt{N}}{\sqrt{\sigma_A^2 + \sigma_B^2}}$$

The drift $\eta$ is the expected z-statistic at the final analysis if the effect is real.
It's a property of the design, and once it's known, the sample size follows by solving the definition for $N$:

$$N = \frac{\eta^2 \left( \sigma_A^2 + \sigma_B^2 \right)}{\delta^2}$$

For a fixed-horizon test the drift is the familiar $\eta_0 = z_{1-\alpha} + z_{1-\beta}$: the test rejects when $Z > z_{1-\alpha}$, and with $Z \sim N(\eta_0, 1)$ that happens with probability $1 - \beta$.
A sequential design needs a larger drift, because its efficacy boundaries are above $z_{1-\alpha}$ at the early looks and because a real effect sometimes gets stopped for futility.

**How the drift is found.** The futility boundaries are built from the type II error spending function $\beta(t)$, the same way the efficacy boundaries are built from $\alpha(t)$:
the boundary $l_k$ is set so that, if the effect is real, the probability to cross it for the first time at look $k$ equals the type II error budget of that look, $\beta(t_k) - \beta(t_{k-1})$.
Those probabilities depend on $\eta$, so the boundaries can only be computed for a given drift, and the algorithm searches for it, `calculate_sequential_bounds` uses bisection between $\eta_0$ and $\sqrt{2} \eta_0$.
If $\eta$ is too small, the futility boundary is still below the efficacy one at the last look and the total type II error is above $\beta$.
If it's too large, the futility boundary crosses the efficacy one too early.
The right drift is where the two boundaries meet exactly at the final analysis, $l_K = u_K$, and the total type II error is exactly $\beta$.

**Why the first futility boundary gives it back.** The function returns the boundaries but not the drift, so we have to recover it.
At the first look there is no history yet: the probability of stopping for futility is a single normal probability, not a multivariate one,

$$P(Z_1 < l_1) = \Phi \left( l_1 - \eta \sqrt{t_1} \right) = \beta(t_1)$$

so the first boundary has a closed form, $l_1 = \Phi^{-1}(\beta(t_1)) + \eta \sqrt{t_1}$, and it can be solved for the drift:

$$\eta = \frac{l_1 - \Phi^{-1}(\beta(t_1))}{\sqrt{t_1}}$$

From the second look on, each boundary depends on the paths that survived the previous looks, there is no closed form there, and that's why the first one is the convenient place to read the drift from.

``` python
_, beta_spending = gatsby.alpha_spending_function(information, iuse=1, alpha=BETA)
eta = (futility[0] - norm.ppf(beta_spending[0])) / np.sqrt(information[0])
eta_fixed = norm.ppf(1 - ALPHA) + norm.ppf(1 - BETA)

print(f"drift of the sequential design: {eta:.4f}")
print(f"drift of a fixed-horizon test:  {eta_fixed:.4f}")
print(f"sample size inflation factor:   {(eta / eta_fixed) ** 2:.3f}")
```

    drift of the sequential design: 2.6997
    drift of a fixed-horizon test:  2.4865
    sample size inflation factor:   1.179

The inflation factor $(\eta / \eta_0)^2$ depends only on $\alpha$, $\beta$, the number of looks and the spending functions, not on the metric, so it's worth knowing for the designs you use most.

Let's check that this drift really delivers the promised error rates.
Under the normal approximation the z-statistics at the looks are a scaled Brownian motion, $Z_k = (W(t_k) + \eta t_k) / \sqrt{t_k}$, so a million paths are cheap to simulate:

``` python
def operating_characteristics(drift, n_paths=1_000_000, seed=0):
    rng = np.random.default_rng(seed)
    steps = rng.normal(size=(n_paths, N_ANALYSES)) * np.sqrt(np.diff(information, prepend=0))
    z = (np.cumsum(steps, axis=1) + drift * information) / np.sqrt(information)

    crossed_efficacy = z >= efficacy
    crossed = crossed_efficacy | (z <= futility)
    crossed[:, -1] = True
    first = crossed.argmax(axis=1)
    return crossed_efficacy[np.arange(n_paths), first].mean()


pd.DataFrame({
    "drift": [0, eta_fixed, eta],
    "probability to stop for efficacy": [operating_characteristics(d) for d in (0, eta_fixed, eta)],
}, index=["no effect", "fixed-test drift", "sequential drift"]).round(4)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>

|                  | drift  | probability to stop for efficacy |
|------------------|--------|----------------------------------|
| no effect        | 0.0000 | 0.0430                           |
| fixed-test drift | 2.4865 | 0.7395                           |
| sequential drift | 2.6997 | 0.8000                           |

</div>

With no effect the test stops for efficacy in less than 5% of cases, a bit less than $\alpha$ because following the futility boundary only removes chances to reject.
With the fixed-test drift the power falls short of 80%, and with the recovered drift it's right on target.

Now the sample size, for a 10% relative lift on a 10% conversion rate:

``` python
P_CONTROL, RELATIVE_MDE = 0.10, 0.10
p_treatment = P_CONTROL * (1 + RELATIVE_MDE)
variance = P_CONTROL * (1 - P_CONTROL) + p_treatment * (1 - p_treatment)
delta = p_treatment - P_CONTROL

N_MAX = int(np.ceil(variance * (eta / delta) ** 2))
N_FIXED = int(np.ceil(variance * (eta_fixed / delta) ** 2))
print(f"maximum sample size: {N_MAX:,} users per arm, {N_MAX / N_FIXED - 1:.0%} more than a fixed test ({N_FIXED:,})")
```

    maximum sample size: 13,695 users per arm, 18% more than a fixed test (11,618)

### One test, look by look

Now let's simulate one experiment with a true 12% lift and compute, at every weekly look, what the Data API decides and everything it doesn't tell:
the z-statistic, the distance to both boundaries, the effect estimate and a **repeated confidence bound**.

The last one deserves a word.
A regular 95% confidence interval computed at every look has the same peeking problem as the p-value.
The repeated bound uses the efficacy boundary $u_k$ of the current look instead of 1.645, $\hat p_B - \hat p_A - u_k \cdot SE$, and the bounds of all looks hold simultaneously with 95% confidence.
Conveniently, the test stops for efficacy exactly when this lower bound crosses zero, up to the pooled vs unpooled standard error.

``` python
def monitor(users_a, conv_a, users_b, conv_b):
    """Everything the Data API decides, and the numbers behind the decision."""
    p_a, p_b = conv_a / users_a, conv_b / users_b
    pooled = (conv_a + conv_b) / (users_a + users_b)
    z = (p_b - p_a) / np.sqrt(pooled * (1 - pooled) * (1 / users_a + 1 / users_b))
    se = np.sqrt(p_a * (1 - p_a) / users_a + p_b * (1 - p_b) / users_b)

    rows, stopped = [], False
    for k in range(len(z)):
        if stopped:
            break
        if z[k] >= efficacy[k]:
            status, stopped = "StopEfficacy", True
        elif k == len(z) - 1:
            status, stopped = "StopFutility", True
        elif z[k] <= futility[k]:
            status, stopped = "PendingAction", True  # non-binding futility: a human decides
        else:
            status = "ContinueSampling"
        rows.append({
            "analysis": k + 1, "users per arm": users_a[k], "control": p_a[k], "treatment": p_b[k],
            "lift": p_b[k] / p_a[k] - 1, "z": z[k], "futility": futility[k], "efficacy": efficacy[k],
            "repeated lower bound": p_b[k] - p_a[k] - efficacy[k] * se[k], "status": status,
        })
    return pd.DataFrame(rows).set_index("analysis")


rng = np.random.default_rng(1)
looks = (information * N_MAX).astype(int)
increments = np.diff(looks, prepend=0)
conv_a = np.cumsum(rng.binomial(increments, P_CONTROL))
conv_b = np.cumsum(rng.binomial(increments, P_CONTROL * 1.12))

report = monitor(looks, conv_a, looks, conv_b)
report.style.format({
    "users per arm": "{:,}", "control": "{:.2%}", "treatment": "{:.2%}", "lift": "{:+.1%}",
    "z": "{:.2f}", "futility": "{:.2f}", "efficacy": "{:.2f}", "repeated lower bound": "{:+.2%}",
})
```

<style type="text/css">
</style>

|   | users per arm | control | treatment | lift | z | futility | efficacy | repeated lower bound | status |
|----|----|----|----|----|----|----|----|----|----|
| analysis |   |   |   |   |   |   |   |   |   |
| 1 | 2,739 | 9.82% | 10.77% | +9.7% | 1.16 | -1.43 | 4.23 | -2.52% | ContinueSampling |
| 2 | 5,478 | 9.51% | 10.79% | +13.4% | 2.21 | -0.03 | 2.89 | -0.39% | ContinueSampling |
| 3 | 8,217 | 9.70% | 10.92% | +12.5% | 2.57 | 0.72 | 2.30 | +0.13% | StopEfficacy |

<details class="code-fold">
<summary>Chart: z-statistic against the boundaries</summary>

``` python
analyses = np.arange(1, N_ANALYSES + 1)
fig = go.Figure()
for values, name, color in [(efficacy, "Efficacy boundary", "#00CC96"), (futility, "Futility boundary", "#EF553B")]:
    fig.add_trace(go.Scatter(
        x=analyses, y=values, name=name, mode="lines+markers",
        line=dict(color=color, width=2, dash="dash"), marker=dict(size=8),
        hovertemplate="analysis %{x}<br>z = %{y:.2f}<extra>" + name + "</extra>",
    ))
fig.add_trace(go.Scatter(
    x=report.index, y=report["z"], name="Observed z", mode="lines+markers",
    line=dict(color="#636EFA", width=2), marker=dict(size=10),
    customdata=report[["lift", "status"]],
    hovertemplate="analysis %{x}<br>z = %{y:.2f}<br>lift = %{customdata[0]:+.1%}<br>%{customdata[1]}<extra></extra>",
))
fig.update_xaxes(title_text="Analysis", dtick=1)
fig.update_yaxes(title_text="z-statistic")
fig.update_layout(
    title={"x": 0.5, "text": "The decision and the numbers behind it"},
    template="plotly_dark",
    legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
);
```

</details>
{{< plotly obj=analytics-toolkit-api-monitoring >}}

At the first look the lift is already almost +10%, but $z = 1.16$ is far below the efficacy boundary of 4.23.
At the second look $z = 2.21$ would pass a naive one-sided test at 5%, the kind of moment when a daily p-value on a dashboard gets a test stopped too early, but the design asks for 2.89, so the API keeps answering `ContinueSampling`.
At the third look $z = 2.57$ crosses 2.30 and the answer is `StopEfficacy`.

This is where the table earns its keep.
The observed lift is +12.5%, and the repeated lower bound for the difference is just +0.13 percentage points: the change is better than control, but the true effect may be much smaller than what we observed.
That's the number to put next to "winner" in the report, and it's not in the API response.
Also keep in mind that the effect observed at an early stop is biased upwards, a test that stops early is more likely to have got lucky on top of the true effect.

### Does it hold

A design is only as good as its error rates, so before trusting our own numbers let's check them with a simulation: 100,000 A/A tests and 100,000 tests with the true 10% lift, stopping at the first boundary crossed.

``` python
def simulate(p_b, n_tests=100_000, follow_futility=True, seed=1):
    rng = np.random.default_rng(seed)
    xa = np.cumsum(rng.binomial(increments, P_CONTROL, (n_tests, N_ANALYSES)), axis=1)
    xb = np.cumsum(rng.binomial(increments, p_b, (n_tests, N_ANALYSES)), axis=1)
    pooled = (xa + xb) / (2 * looks)
    z = (xb - xa) / looks / np.sqrt(pooled * (1 - pooled) * 2 / looks)

    crossed_efficacy = z >= efficacy
    crossed = crossed_efficacy | (z <= futility) if follow_futility else crossed_efficacy.copy()
    crossed[:, -1] = True  # the last analysis always ends the test
    first = crossed.argmax(axis=1)
    rejected = crossed_efficacy[np.arange(n_tests), first]
    return rejected.mean(), looks[first].mean()


rows = []
for label, p_b in [("A/A test", P_CONTROL), ("10% lift", p_treatment)]:
    for follow in (True, False):
        rate, avg_n = simulate(p_b, follow_futility=follow)
        rows.append({"scenario": label, "futility": "followed" if follow else "ignored",
                     "share of significant tests": rate, "average users per arm": avg_n})

pd.DataFrame(rows).set_index(["scenario", "futility"]).style.format(
    {"share of significant tests": "{:.1%}", "average users per arm": "{:,.0f}"}
)
```

<style type="text/css">
</style>

<table id="T_919e7" data-quarto-postprocess="true">
<thead>
<tr>
<th class="blank" data-quarto-table-cell-role="th"> </th>
<th class="blank level0" data-quarto-table-cell-role="th"> </th>
<th id="T_919e7_level0_col0" class="col_heading level0 col0" data-quarto-table-cell-role="th">share of significant tests</th>
<th id="T_919e7_level0_col1" class="col_heading level0 col1" data-quarto-table-cell-role="th">average users per arm</th>
</tr>
<tr>
<th class="index_name level0" data-quarto-table-cell-role="th">scenario</th>
<th class="index_name level1" data-quarto-table-cell-role="th">futility</th>
<th class="blank col0" data-quarto-table-cell-role="th"> </th>
<th class="blank col1" data-quarto-table-cell-role="th"> </th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="2" id="T_919e7_level0_row0" class="row_heading level0 row0" data-quarto-table-cell-role="th">A/A test</td>
<td id="T_919e7_level1_row0" class="row_heading level1 row0" data-quarto-table-cell-role="th">followed</td>
<td id="T_919e7_row0_col0" class="data row0 col0">4.4%</td>
<td id="T_919e7_row0_col1" class="data row0 col1">7,403</td>
</tr>
<tr>
<td id="T_919e7_level1_row1" class="row_heading level1 row1" data-quarto-table-cell-role="th">ignored</td>
<td id="T_919e7_row1_col0" class="data row1 col0">5.0%</td>
<td id="T_919e7_row1_col1" class="data row1 col1">13,581</td>
</tr>
<tr>
<td rowspan="2" id="T_919e7_level0_row2" class="row_heading level0 row2" data-quarto-table-cell-role="th">10% lift</td>
<td id="T_919e7_level1_row2" class="row_heading level1 row2" data-quarto-table-cell-role="th">followed</td>
<td id="T_919e7_row2_col0" class="data row2 col0">80.1%</td>
<td id="T_919e7_row2_col1" class="data row2 col1">9,539</td>
</tr>
<tr>
<td id="T_919e7_level1_row3" class="row_heading level1 row3" data-quarto-table-cell-role="th">ignored</td>
<td id="T_919e7_row3_col0" class="data row3 col0">84.5%</td>
<td id="T_919e7_row3_col1" class="data row3 col1">10,329</td>
</tr>
</tbody>
</table>

Both error rates are where the design promised them: 5% false positives if the futility boundary is ignored, slightly fewer if it's followed, and 80% power.
And the reason to bother with sequential testing in the first place: following both boundaries, an A/A test ends on average after 7,400 users per arm, and a test with a real effect after 9,500, compared with 11,618 for a fixed-horizon test with the same power.

### A few extensions

- **More than two arms.** The API accepts any number of `ss`/`e` pairs, and the statistics have to account for multiple comparisons with the control, [Dunnett's correction](../dunnett-correction/) is the most powerful way to do it.
- **Relative lift interval.** The repeated bound above is for the absolute difference, for the relative one the [delta method](../delta-method/) gives the standard error.
- **Do no harm tests.** If the goal is to show the change is not worse, shift the null hypothesis by the margin as described in [the non-inferiority post](../non-inferiority-test/), the boundaries stay the same.
- **Dashboards.** The z-statistic and the bounds are plain arithmetic, so they fit into a BI tool, and [the post on significance in BI tools](../bi-significance/) shows how to get p-values there without a normal CDF.

## Conclusion

The Analytics Toolkit Data API is a good fit for one job: feeding AGILE tests from your warehouse on schedule and alerting when a decision is reached.
It is not a statistics engine for the rest of your stack, the response is a verdict without the numbers, and every test is still designed by hand on the Agency plan.

If that's enough, twenty lines of Python remove the weekly copy-paste.
If you need the numbers, the boundaries and the sample size of a group sequential design are a few calls to an open-source library, and computing them yourself has a bonus: you can see, and check, every number behind the decision.

## References

1.  [Analytics Toolkit: Custom API for A/B test data](https://www.analytics-toolkit.com/learning-center/how-to/custom-api-ab-test-data/)
2.  [Analytics Toolkit: A/B test setup API](https://www.analytics-toolkit.com/learning-center/how-to/ab-test-setup-api/) and [reporting API](https://www.analytics-toolkit.com/learning-center/how-to/ab-test-reporting-api/)
3.  Georgiev, G. Z. (2017). [Efficient A/B Testing in Conversion Rate Optimization: The AGILE Statistical Method](https://www.analytics-toolkit.com/pdf/Efficient_AB_Testing_in_Conversion_Rate_Optimization_-_The_AGILE_Statistical_Method_2017.pdf)
4.  Jennison, C., Turnbull, B. W. (2000). Group Sequential Methods with Applications to Clinical Trials. Chapman and Hall/CRC.
