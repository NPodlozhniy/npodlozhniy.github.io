---
title: A/B Test Significance in a BI Tool That Has No Normal CDF
author: Nikita Podlozhniy
summary: >-
  Tableau, ThoughtSpot, Looker Studio and BigQuery can't turn a z-score into a
  p-value out of the box. A one-line approximation of the normal CDF can, here
  is how accurate it is, plus ready-to-paste formulas.
date: '2026-02-24'
draft: false
format:
  hugo-md:
    output-file: bi-significance.md
    html-math-method: katex
    code-fold: true
jupyter: python3
execute:
  enabled: false
  cache: true
tags:
  - ab-testing
  - hypothesis-testing
  - bi
categories:
  - posts
---


<!-- comment it out
<script src="https://cdn.jsdelivr.net/npm/requirejs@2.3.6/require.min.js" integrity="sha384-c9c+LnTbwQ3aujuU7ULEPVvgLs+Fn6fJUvIGTsuu1ZcCf11fiEubah0ttpca4ntM sha384-6V1/AdqZRWk1KAlWbKBlGhN7VG4iE/yAZcO6NZPMF8od0vukrvr0tg4qY6NSrItx" crossorigin="anonymous"></script>
<script src="https://cdn.jsdelivr.net/npm/jquery@3.5.1/dist/jquery.min.js" integrity="sha384-ZvpUoO/+PpLXR1lu4jmpXWu80pZlYUAfxl5NsBMWOEPSjUn/6Z/hRTt8+pR6L4N2" crossorigin="anonymous" data-relocate-top="true"></script>
<script type="application/javascript">define('jquery', [],function() {return window.jQuery;})</script>
-->


---title: "A/B Test Significance in a BI Tool That Has No Normal CDF"author: "Nikita Podlozhniy"summary: "Tableau, ThoughtSpot, Looker Studio and BigQuery can't turn a z-score into a p-value out of the box. A one-line approximation of the normal CDF can, here is how accurate it is, plus ready-to-paste formulas."date: "2026-02-24"draft: falseformat: hugo-md: output-file: "bi-significance.md" html-math-method: katex code-fold: truejupyter: python3execute: enabled: false cache: truetags: - ab-testing - hypothesis-testing - bicategories: - posts---

## Background

Sooner or later every analyst gets this request: *"Can we just see on the dashboard whether the test is significant?"*
The data is already there, users and conversions per variant, and a two-proportion z-test is a few lines of arithmetic.
The catch is the very last step: turning a z-score into a p-value needs the standard normal CDF $\Phi$, and many BI tools simply don't have it.

The first time I hit this wall was in ThoughtSpot.
My workaround was a lookup ladder generated in Python: a long `if ... else if ...` formula mapping z-score thresholds to p-values.
It worked, but it was a wall of text nobody could review, and it resolved only the region below $p = 0.01$.

There is a much cleaner way: a closed-form approximation of $\Phi$ that uses nothing but `exp`, `abs` and arithmetic.
This post checks how accurate the popular approximations are and gives formulas you can paste into SQL, Tableau, ThoughtSpot and Looker Studio.

### Which tools need it

I checked the official function references (December 2026):

| Tool | Normal CDF built in | What is available instead |
|:-----------------------|:-----------------------|:-----------------------|
| Excel, Google Sheets | `NORM.S.DIST(z, TRUE)` | not needed |
| Power BI (DAX) | `NORM.S.DIST(z, TRUE)` | not needed |
| Looker | `norm_s_dist(z, yes)`, table calculations only | approximation in LookML measures |
| PostgreSQL | no, but `erf` exists | $\Phi(z) = (1 + erf(z / \sqrt{2})) / 2$ |
| Tableau | no | `EXP`, `SQRT`, `ABS`, `^` |
| ThoughtSpot | no | `exp`, `sqrt`, `abs`, `pow` |
| BigQuery | no | `EXP`, `SQRT`, `ABS` |
| Looker Studio | no, and no `EXP` either | `POWER(2.718281828459045, x)` |

So if your dashboard lives in any of the bottom four rows, read on.

## The test

For a conversion metric with $x$ converted users out of $n$ in each arm, the classic two-proportion z-test uses the pooled rate under the null hypothesis:

$$\hat p_A = \frac{x_A}{n_A}, \quad \hat p_B = \frac{x_B}{n_B}, \quad \hat p = \frac{x_A + x_B}{n_A + n_B}$$

$$Z = \frac{\hat p_B - \hat p_A}{\sqrt{\hat p (1 - \hat p) \left( \frac{1}{n_A} + \frac{1}{n_B} \right)}}, \qquad p = 2 \left( 1 - \Phi(|Z|) \right)$$

For a continuous metric, such as revenue per user, a BI tool can't keep the raw values in a formula, but it always has three aggregates per arm: `COUNT(x)`, `SUM(x)` and `SUM(x*x)`.
That is enough for the mean and the variance, and so for the Welch z-statistic:

$$\bar x = \frac{\sum x}{n}, \quad s^2 = \frac{\sum x^2 - n \bar x^2}{n - 1}, \qquad Z = \frac{\bar x_B - \bar x_A}{\sqrt{s_A^2 / n_A + s_B^2 / n_B}}$$

With thousands of users per arm the t-distribution is indistinguishable from the normal one, so the same $\Phi$ finishes the job.
Everything up to $Z$ is arithmetic every tool supports, $\Phi$ is the only missing piece.

<details class="code-fold">
<summary>Imports</summary>

``` python
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import norm
```

</details>

## Approximating the normal CDF

Three well-known closed forms, all built from `exp` and arithmetic:

1.  **Logistic**, the classic from psychometrics: $\Phi(z) \approx \frac{1}{1 + e^{-1.702 z}}$
2.  **Bowling et al. (2009)**, a logistic with a cubic term: $\Phi(z) \approx \frac{1}{1 + e^{-0.07056 z^3 - 1.5976 z}}$, the authors report a maximum absolute error of $1.4 \cdot 10^{-4}$
3.  **Abramowitz and Stegun 26.2.17**, a polynomial in $t = 1 / (1 + 0.2316419 |z|)$ times the normal density, with an error below $7.5 \cdot 10^{-8}$:

$$1 - \Phi(z) \approx \varphi(z) \left( b_1 t + b_2 t^2 + b_3 t^3 + b_4 t^4 + b_5 t^5 \right), \quad \varphi(z) = \frac{e^{-z^2 / 2}}{\sqrt{2 \pi}}$$

The two logistic forms are symmetric, which makes the two-sided p-value a one-liner:

$$p \approx \frac{2}{1 + e^{0.07056 |Z|^3 + 1.5976 |Z|}}$$

``` python
def p_logistic(z):
    return 2 / (1 + np.exp(1.702 * np.abs(z)))


def p_bowling(z):
    z = np.abs(z)
    return 2 / (1 + np.exp(0.07056 * z**3 + 1.5976 * z))


AS_COEFFICIENTS = (0.319381530, -0.356563782, 1.781477937, -1.821255978, 1.330274429)


def p_abramowitz_stegun(z):
    z = np.abs(z)
    t = 1 / (1 + 0.2316419 * z)
    polynomial = sum(b * t ** (k + 1) for k, b in enumerate(AS_COEFFICIENTS))
    return 2 * np.exp(-z**2 / 2) / np.sqrt(2 * np.pi) * polynomial


def p_exact(z):
    return 2 * norm.sf(np.abs(z))


approximations = {
    "Logistic": p_logistic,
    "Bowling et al.": p_bowling,
    "Abramowitz-Stegun": p_abramowitz_stegun,
}
```

The p-values that matter for a decision sit in the tail, so let's look at the usual critical values first.

<details class="code-fold">
<summary>P-values at the usual critical values</summary>

``` python
critical = pd.Series({"alpha = 0.10": 1.6449, "alpha = 0.05": 1.9600, "alpha = 0.01": 2.5758, "alpha = 0.001": 3.2905})

table = pd.DataFrame({"z": critical, "exact": p_exact(critical)})
for name, f in approximations.items():
    table[name] = f(critical)

table.style.format({"z": "{:.4f}", "exact": "{:.5f}", **{name: "{:.5f}" for name in approximations}})
```

</details>
<style type="text/css">
</style>

|               | z      | exact   | Logistic | Bowling et al. | Abramowitz-Stegun |
|---------------|--------|---------|----------|----------------|-------------------|
| alpha = 0.10  | 1.6449 | 0.09999 | 0.11469  | 0.10024        | 0.09999           |
| alpha = 0.05  | 1.9600 | 0.05000 | 0.06872  | 0.05005        | 0.05000           |
| alpha = 0.01  | 2.5758 | 0.01000 | 0.02464  | 0.00973        | 0.01000           |
| alpha = 0.001 | 3.2905 | 0.00100 | 0.00737  | 0.00084        | 0.00100           |

The plain logistic looks elegant but it is not usable for a decision: at $Z = 1.96$ it reports $p = 0.069$, so every borderline winner disappears from the dashboard.
The Bowling formula is spot on at $\alpha = 0.05$ and off by a few percent at $\alpha = 0.01$.
Abramowitz-Stegun agrees with scipy to five decimals everywhere.

The chart below shows the relative error of the p-value along the whole range.

<details class="code-fold">
<summary>Relative error chart</summary>

``` python
z = np.linspace(0.01, 4.5, 900)
exact = p_exact(z)
colors = ["#EF553B", "#636EFA", "#00CC96"]

fig = go.Figure()
for (name, f), color in zip(approximations.items(), colors):
    fig.add_trace(go.Scatter(
        x=z, y=np.abs(f(z) - exact) / exact, name=name, mode="lines",
        line=dict(color=color, width=2),
        hovertemplate="z = %{x:.2f}<br>relative error = %{y:.2%}<extra>" + name + "</extra>",
    ))

for value, label in [(1.96, "p = 0.05"), (2.5758, "p = 0.01"), (3.2905, "p = 0.001")]:
    fig.add_vline(x=value, line=dict(color="gray", width=1, dash="dot"),
                  annotation_text=label, annotation_position="top")

fig.update_yaxes(type="log", title_text="|approximate p - exact p| / exact p", tickformat=".0e")
fig.update_xaxes(title_text="|Z|")
fig.update_layout(
    title={"x": 0.5, "text": "Relative error of the two-sided p-value"},
    hovermode="x unified", template="plotly_dark",
    legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
);
```

</details>
{{< plotly obj=bi-significance-approximation-error >}}

Another way to put it: how often does an approximation flip the decision compared with the exact p-value?
I generated a million z-scores from $N(0, 1.5^2)$, a mix of null and moderate effects that puts plenty of mass around the critical value, and compared the decisions at $\alpha = 0.05$ and at a strict $\alpha = 0.001$.

<details class="code-fold">
<summary>Decision flips</summary>

``` python
rng = np.random.default_rng(2026)
z_scores = rng.normal(0, 1.5, 1_000_000)

flips = pd.DataFrame({
    f"alpha = {alpha}": {
        name: np.mean((f(z_scores) < alpha) != (p_exact(z_scores) < alpha)) for name, f in approximations.items()
    }
    for alpha in [0.05, 0.001]
})
flips.style.format("{:.4%}")
```

</details>
<style type="text/css">
</style>

|                   | alpha = 0.05 | alpha = 0.001 |
|-------------------|--------------|---------------|
| Logistic          | 3.9577%      | 2.5539%       |
| Bowling et al.    | 0.0095%      | 0.2178%       |
| Abramowitz-Stegun | 0.0000%      | 0.0001%       |

So the rule of thumb is:

- **Bowling et al.** for the everyday dashboard at $\alpha = 0.05$: one line, one decision in ten thousand differs from the exact one, and only at the third decimal of the p-value.
- **No p-value at all** when the threshold is far in the tail, like a sample ratio mismatch alarm at $p < 0.001$ or a Bonferroni-corrected $\alpha$.
  For a fixed threshold, compare $|Z|$ with the critical value, a constant computed once, for example $3.29$ for a two-sided $0.001$.

## Ready-to-paste formulas

Computing $Z$ is plain arithmetic that every tool handles with its usual aggregations, the only missing piece is the p-value.
Here it is for a column or a calculated field named `Z`, in the syntax of each tool.

**SQL**, BigQuery, Redshift or any other warehouse:

``` sql
2 / (1 + exp(0.07056 * abs(z) * abs(z) * abs(z) + 1.5976 * abs(z))) as p_value
```

**Tableau**:

    2 / (1 + EXP(0.07056 * ABS([Z])^3 + 1.5976 * ABS([Z])))

**ThoughtSpot**, where a formula can reference another formula by name:

    2 / ( 1 + exp ( 0.07056 * pow ( abs ( z ) , 3 ) + 1.5976 * abs ( z ) ) )

**Looker Studio**, which has no `EXP`, but $e^x$ is just `POWER` with Euler's number as the base:

    2 / (1 + POWER(2.718281828459045, 0.07056 * POWER(ABS(Z), 3) + 1.5976 * ABS(Z)))

SQLite ships with Python, so let's run the SQL version on a simulated experiment and compare it with scipy.

<details class="code-fold">
<summary>Run the SQL formula on a simulated experiment</summary>

``` python
rng = np.random.default_rng(4)
n_users = 40_000
users = pd.DataFrame({"variant": rng.choice(["A", "B"], n_users)})
users["converted"] = rng.binomial(1, np.where(users["variant"] == "A", 0.100, 0.106))

arms = users.groupby("variant")["converted"].agg(n="count", x="sum")
n_a, x_a, n_b, x_b = *arms.loc["A"], *arms.loc["B"]
p_pool = (x_a + x_b) / (n_a + n_b)
z = (x_b / n_b - x_a / n_a) / np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))

QUERY = "select z, 2 / (1 + exp(0.07056 * abs(z) * abs(z) * abs(z) + 1.5976 * abs(z))) as p_value from experiment"
with sqlite3.connect(":memory:") as connection:
    pd.DataFrame({"z": [z]}).to_sql("experiment", connection, index=False)
    result = pd.read_sql(QUERY, connection)

result.insert(0, "users A", n_a)
result.insert(1, "users B", n_b)
result["p_value_scipy"] = p_exact(result["z"])
result
```

</details>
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

|     | users A | users B | z        | p_value  | p_value_scipy |
|-----|---------|---------|----------|----------|---------------|
| 0   | 20079   | 19921   | 1.975536 | 0.048248 | 0.048207      |

</div>

A borderline result on purpose, right at the 5% threshold, and the one-line formula agrees with scipy to the fourth decimal.

## Beyond the p-value

Once the p-value is solved, the rest of a decent experiment card is plain arithmetic.

**Confidence interval for the difference.** For the interval, use the unpooled standard error, the critical value is a constant, $1.96$ for 95%:

$$\hat p_B - \hat p_A \pm 1.96 \sqrt{\frac{\hat p_A (1 - \hat p_A)}{n_A} + \frac{\hat p_B (1 - \hat p_B)}{n_B}}$$

**Relative lift.** Stakeholders want "+7%", not "+0.7 pp".
Dividing the interval above by $\hat p_A$ ignores the uncertainty of the denominator, which is noticeable on small samples.
The proper interval comes from the delta method, and it's still arithmetic, see [the delta method post](../delta-method/) for the formula.

**Sample ratio mismatch.** If the split was 50/50, the number of users in A is binomial, so

$$Z_{SRM} = \frac{n_A - n_B}{\sqrt{n_A + n_B}}$$

The usual alarm level is $p < 0.001$, far in the tail where the one-liner is off by about 16%, so here compare $|Z_{SRM}|$ with $3.29$ instead of computing a p-value.

<details class="code-fold">
<summary>SRM check on the simulated experiment</summary>

``` python
z_srm = (n_a - n_b) / np.sqrt(n_a + n_b)
print(f"users A = {n_a}, users B = {n_b}, Z = {z_srm:.3f}, alarm: {abs(z_srm) > 3.29}")
print(f"for reference, the exact SRM p-value is {p_exact(z_srm):.3f}")
```

</details>

    users A = 20079, users B = 19921, Z = 0.790, alarm: False
    for reference, the exact SRM p-value is 0.430

## Pitfalls a formula can't fix

A significance column on a dashboard is convenient, and it also makes a few mistakes very easy to make:

1.  **Peeking.** A dashboard refreshes every day, and someone will stop the test the first morning the cell turns green.
    With a fixed-horizon p-value checked daily the false positive rate is several times the nominal $\alpha$.
    Either show the verdict only after the planned sample size is reached, or precompute group sequential boundaries offline and compare $Z$ with them, as described in [the sequential testing guide](../sequential-testing/).
2.  **Many variants, many metrics.** Ten metrics at $\alpha = 0.05$ give a 40% chance of at least one false winner.
    Adjust the threshold, for several variants against one control [Dunnett's correction](../dunnett-correction/) is the most powerful option, and with a corrected $\alpha$ you are again in the tail, so compare $|Z|$ with the corrected critical value.
3.  **The unit of analysis.** The formulas above assume one row per user.
    Conversion per session or revenue per order is a ratio metric whose observations are not independent, the variance has to be computed with [linearization](../linearization/) or the delta method, otherwise the p-values are too optimistic.
4.  **Variance reduction.** A BI p-value is the plain one, no [CUPED](../cuped/), so expect it to be less sensitive than the analysis in your experimentation platform.
    It's a monitoring aid, the final readout still deserves a proper notebook.

## Conclusion

A missing normal CDF is no reason for a lookup table or for exporting the data to a spreadsheet.
One line, $p \approx 2 / (1 + e^{0.07056 |Z|^3 + 1.5976 |Z|})$, gives a p-value good to three decimals in any tool that has `exp`, and for thresholds far in the tail a precomputed critical value does the job without any p-value.
Just keep in mind that a p-value that is always one refresh away invites peeking, decide when you are going to look before the test starts.

## References

1.  Bowling, S. R., Khasawneh, M. T., Kaewkuekool, S., Cho, B. R. (2009). [A logistic approximation to the cumulative normal distribution](https://www.jiem.org/index.php/jiem/article/view/60). Journal of Industrial Engineering and Management, 2(1), 114-127.
2.  Abramowitz, M., Stegun, I. A. (1964). Handbook of Mathematical Functions, formula 26.2.17.
3.  [ThoughtSpot formula function reference](https://docs.thoughtspot.com/cloud/latest/formula-reference)
4.  [Tableau number functions](https://help.tableau.com/current/pro/desktop/en-us/functions_functions_number.htm)
5.  [Looker Studio function list](https://support.google.com/looker-studio/table/6379764)
