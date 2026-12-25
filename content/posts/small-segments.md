---
title: 'Ranking Small Segments: Why Your Top 10 Towns Have a Handful of Users'
author: Nikita Podlozhniy
summary: >-
  Sort segments by conversion rate and the leaderboard fills up with tiny ones.
  A funnel plot shows why, and a simulation compares three fixes: a size cutoff,
  the Wilson bound and empirical Bayes shrinkage.
date: '2026-10-13'
draft: false
format:
  hugo-md:
    output-file: small-segments.md
    html-math-method: katex
    code-fold: true
jupyter: python3
execute:
  enabled: false
  cache: true
tags:
  - statistics
  - bayesian-inference
  - small-samples
categories:
  - posts
---


<!-- comment it out
<script src="https://cdn.jsdelivr.net/npm/requirejs@2.3.6/require.min.js" integrity="sha384-c9c+LnTbwQ3aujuU7ULEPVvgLs+Fn6fJUvIGTsuu1ZcCf11fiEubah0ttpca4ntM sha384-6V1/AdqZRWk1KAlWbKBlGhN7VG4iE/yAZcO6NZPMF8od0vukrvr0tg4qY6NSrItx" crossorigin="anonymous"></script>
<script src="https://cdn.jsdelivr.net/npm/jquery@3.5.1/dist/jquery.min.js" integrity="sha384-ZvpUoO/+PpLXR1lu4jmpXWu80pZlYUAfxl5NsBMWOEPSjUn/6Z/hRTt8+pR6L4N2" crossorigin="anonymous" data-relocate-top="true"></script>
<script type="application/javascript">define('jquery', [],function() {return window.jQuery;})</script>
-->


---title: "Ranking Small Segments: Why Your Top 10 Towns Have a Handful of Users"author: "Nikita Podlozhniy"summary: "Sort segments by conversion rate and the leaderboard fills up with tiny ones. A funnel plot shows why, and a simulation compares three fixes: a size cutoff, the Wilson bound and empirical Bayes shrinkage."date: "2026-10-13"draft: falseformat: hugo-md: output-file: "small-segments.md" html-math-method: katex code-fold: truejupyter: python3execute: enabled: false cache: truetags: - statistics - bayesian-inference - small-samplescategories: - posts---

## Background

A request every analyst has seen in some form: *"Which towns convert best? We want to use them as a seed for lookalike audiences."*
Same story with landing pages, ad creatives, sales reps or product categories, anything with a long tail of small segments.

The obvious answer is to group by town, compute the conversion rate and sort.
And the obvious answer is wrong: the top of the list is full of towns with a handful of users, where a single conversion out of 3 visitors makes a 33% "conversion rate".
Next week a different set of tiny towns will be on top.

This post shows why it happens, and compares three practical fixes on simulated data where the true conversion rate of every town is known:

1.  a minimum size cutoff,
2.  ranking by the lower bound of the Wilson confidence interval,
3.  empirical Bayes shrinkage.

<details class="code-fold">
<summary>Imports</summary>

``` python
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.optimize import minimize
from scipy.stats import betabinom, norm
```

</details>

## The data

Real town sizes are extremely skewed: a few cities bring thousands of users, most towns bring a few dozen.
A log-normal distribution reproduces that shape well.
Each town also gets its own true conversion rate drawn from a Beta distribution around 8%, so the differences between towns are real, but moderate.

``` python
N_TOWNS = 800
MEAN_RATE = 0.08
CONCENTRATION = 150  # the larger, the more similar the towns are


def simulate_towns(rng, n_towns=N_TOWNS):
    users = np.maximum(1, np.round(rng.lognormal(mean=4.6, sigma=1.7, size=n_towns))).astype(int)
    true_rate = rng.beta(MEAN_RATE * CONCENTRATION, (1 - MEAN_RATE) * CONCENTRATION, size=n_towns)
    conversions = rng.binomial(users, true_rate)
    return pd.DataFrame({"users": users, "conversions": conversions, "true_rate": true_rate})


towns = simulate_towns(np.random.default_rng(42))
towns["rate"] = towns["conversions"] / towns["users"]

print(f"{len(towns)} towns, {towns['users'].sum():,} users, {towns['conversions'].sum():,} conversions")
print(f"median town size: {towns['users'].median():.0f} users, largest: {towns['users'].max():,}")
print(f"towns with fewer than 20 users: {(towns['users'] < 20).mean():.0%}")
```

    800 towns, 297,728 users, 23,468 conversions
    median town size: 98 users, largest: 14,095
    towns with fewer than 20 users: 18%

Now the naive leaderboard:

<details class="code-fold">
<summary>Raw top 10</summary>

``` python
naive_top = towns.sort_values(["rate", "users"], ascending=False).head(10)
naive_top.style.format({"rate": "{:.1%}", "true_rate": "{:.1%}"})
```

</details>
<style type="text/css">
</style>

|     | users | conversions | true_rate | rate  |
|-----|-------|-------------|-----------|-------|
| 142 | 3     | 1           | 10.1%     | 33.3% |
| 463 | 3     | 1           | 15.8%     | 33.3% |
| 498 | 3     | 1           | 7.0%      | 33.3% |
| 145 | 49    | 15          | 14.1%     | 30.6% |
| 520 | 19    | 5           | 6.5%      | 26.3% |
| 776 | 16    | 4           | 7.4%      | 25.0% |
| 791 | 12    | 3           | 10.9%     | 25.0% |
| 702 | 17    | 4           | 14.6%     | 23.5% |
| 414 | 61    | 14          | 11.6%     | 23.0% |
| 71  | 14    | 3           | 9.0%      | 21.4% |

Seven of the top 10 towns have fewer than 20 users, and their true conversion rates average about 11%, nowhere near the observed 21-33%.
Some of them are genuinely good towns, but the leaderboard can't tell them apart from the lucky ones.
The leaderboard ranks noise, not towns.

## The funnel plot

The picture that makes the problem obvious is a **funnel plot**: the conversion rate of each segment against its size, with control limits around the overall rate $\bar p$.
If all towns had the same true rate, 95% of them would fall inside $\bar p \pm 1.96 \sqrt{\bar p (1 - \bar p) / n}$, and 99.8% inside the limits with $3.09$ instead of $1.96$.

<details class="code-fold">
<summary>Funnel plot</summary>

``` python
overall = towns["conversions"].sum() / towns["users"].sum()
n_grid = np.logspace(0, np.log10(towns["users"].max() * 1.2), 300)

fig = go.Figure()
for z, label, dash in [(1.96, "95% limits", "dash"), (3.09, "99.8% limits", "dot")]:
    half_width = z * np.sqrt(overall * (1 - overall) / n_grid)
    for sign, show in [(1, True), (-1, False)]:
        fig.add_trace(go.Scatter(
            x=n_grid, y=np.clip(overall + sign * half_width, 0, 1), mode="lines", name=label,
            line=dict(color="gray", width=2, dash=dash), legendgroup=label, showlegend=show, hoverinfo="skip",
        ))

others = towns.drop(naive_top.index)
for data, name, color, size in [(others, "Town", "#636EFA", 8), (naive_top, "Naive top 10", "#EF553B", 10)]:
    fig.add_trace(go.Scatter(
        x=data["users"], y=data["rate"], mode="markers", name=name,
        marker=dict(color=color, size=size, opacity=0.8, line=dict(color="#111111", width=1)),
        customdata=data[["conversions", "true_rate"]],
        hovertemplate="users = %{x}<br>conversions = %{customdata[0]}<br>rate = %{y:.1%}"
                      "<br>true rate = %{customdata[1]:.1%}<extra></extra>",
    ))

fig.add_hline(y=overall, line=dict(color="white", width=1), annotation_text=f"overall {overall:.1%}")
fig.update_xaxes(type="log", title_text="Users in town (log scale)")
fig.update_yaxes(title_text="Conversion rate", tickformat=".0%", range=[0, 0.4])
fig.update_layout(
    title={"x": 0.5, "text": "Funnel plot: conversion rate by town size"},
    template="plotly_dark",
    legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
);
```

</details>
{{< plotly obj=small-segments-funnel >}}

The funnel shape is the whole story: the smaller the town, the wider the spread, purely because of sampling noise.
The naive top 10 sits at the wide mouth of the funnel.
Meanwhile the towns that are really interesting are the ones *outside the limits on the right*, large enough to be trusted and still far from the average.

How much of the spread is real? The observed standard deviation of the town rates is a mix of the true differences and the noise:

<details class="code-fold">
<summary>Observed vs true spread</summary>

``` python
print(f"standard deviation of observed rates: {towns['rate'].std():.3f}")
print(f"standard deviation of true rates:     {towns['true_rate'].std():.3f}")
```

</details>

    standard deviation of observed rates: 0.046
    standard deviation of true rates:     0.022

Most of what we see is noise: the observed spread is twice the true one, so about three quarters of the variance between towns is sampling noise.
If you need a formal answer to "do the towns differ at all", it's a test of homogeneity of a contingency table, covered in [the post on homogeneity tests](../contingency-test/), but the more useful question here is *which* towns, and that's a ranking problem.

## Fix 1: a size cutoff

The most common fix, and the one I used the first time: drop the small towns.
The threshold shouldn't be a round number pulled out of thin air, though, a defensible rule is to keep as many towns as possible while losing at most 20% of the users.
Sort towns by size and find where the cumulative share of users crosses 80%:

``` python
def coverage_cutoff(users, share=0.8):
    """Smallest town size such that towns at least this large hold `share` of all users."""
    sizes = np.sort(np.asarray(users))[::-1]
    cumulative_share = np.cumsum(sizes) / sizes.sum()
    return sizes[np.searchsorted(cumulative_share, share)]


min_users = coverage_cutoff(towns["users"])
kept = towns["users"] >= min_users
print(f"cutoff: {min_users} users")
print(f"kept {kept.mean():.0%} of towns holding {towns.loc[kept, 'users'].sum() / towns['users'].sum():.0%} of users")
```

    cutoff: 356 users
    kept 21% of towns holding 80% of users

<details class="code-fold">
<summary>Coverage curve</summary>

``` python
thresholds = np.unique(towns["users"])
share_towns = [(towns["users"] >= t).mean() for t in thresholds]
share_users = [towns.loc[towns["users"] >= t, "users"].sum() / towns["users"].sum() for t in thresholds]

fig = go.Figure()
for values, name, color in [(share_users, "Share of users kept", "#00CC96"), (share_towns, "Share of towns kept", "#AB63FA")]:
    fig.add_trace(go.Scatter(
        x=thresholds, y=values, name=name, mode="lines", line=dict(color=color, width=2, shape="hv"),
        hovertemplate="cutoff = %{x}<br>%{y:.0%}<extra>" + name + "</extra>",
    ))
fig.add_vline(x=min_users, line=dict(color="gray", width=1, dash="dot"))
# on a log axis annotations take log10 coordinates, unlike shapes
fig.add_annotation(x=np.log10(min_users), y=1.06, yref="paper", text=f"cutoff = {min_users}", showarrow=False)
fig.update_xaxes(type="log", title_text="Minimum users per town (log scale)")
fig.update_yaxes(title_text="Share kept", tickformat=".0%")
fig.update_layout(
    title={"x": 0.5, "text": "What a size cutoff keeps"},
    hovermode="x unified", template="plotly_dark",
    legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
);
```

</details>
{{< plotly obj=small-segments-coverage >}}

That's the appeal and the problem in one chart: four out of five towns are gone, but most of the users stay.
It's simple and easy to explain.
On the other hand, the threshold is still arbitrary, the towns just above it are still noisy, and a small town can never make the list, however good it is.

## Fix 2: the Wilson lower bound

Instead of throwing data away, rank by a pessimistic estimate: the lower bound of a confidence interval, "the conversion rate we are fairly sure the town has at least".
The Wilson score interval behaves well for small $n$ and rates close to 0, unlike the normal approximation:

$$L = \frac{\hat p + \frac{z^2}{2n} - z \sqrt{\frac{\hat p (1 - \hat p)}{n} + \frac{z^2}{4 n^2}}}{1 + \frac{z^2}{n}}$$

With $z = 1.96$, a town with 2 conversions out of 3 users gets $L = 21\%$, and a town with 200 out of 1,000 gets $L = 18\%$, so the evidence still loses to the anecdote here, but only just.

``` python
def wilson_lower_bound(conversions, users, z=1.96):
    p = conversions / users
    center = p + z**2 / (2 * users)
    spread = z * np.sqrt(p * (1 - p) / users + z**2 / (4 * users**2))
    return (center - spread) / (1 + z**2 / users)


print(f"2 of 3:       {wilson_lower_bound(2, 3):.1%}")
print(f"200 of 1,000: {wilson_lower_bound(200, 1000):.1%}")
```

    2 of 3:       20.8%
    200 of 1,000: 17.6%

## Fix 3: empirical Bayes shrinkage

The Bayesian view: before seeing a town's data we already know something, towns in general convert around 8% and rarely far from it.
Encode that as a $Beta(\alpha, \beta)$ prior, and the posterior mean of a town's rate becomes

$$\hat p_{EB} = \frac{x + \alpha}{n + \alpha + \beta}$$

The prior acts as $\alpha + \beta$ pseudo-users with the average rate added to every town.
A town with 3 users barely moves away from the average, a town with 5,000 users keeps its own rate.
If the Beta-Binomial pair is new to you, there's an introduction in [the post on Bayesian A/B testing](../bayesian-test/).

The "empirical" part: $\alpha$ and $\beta$ are not guessed, they are estimated from all the towns at once, by maximizing the beta-binomial likelihood of the observed conversions.

``` python
def fit_beta_prior(conversions, users):
    """Maximum likelihood estimate of the Beta prior from beta-binomial counts."""
    def negative_log_likelihood(log_params):
        a, b = np.exp(log_params)
        return -betabinom.logpmf(conversions, users, a, b).sum()

    mean = conversions.sum() / users.sum()
    start = np.log([mean * 50, (1 - mean) * 50])
    a, b = np.exp(minimize(negative_log_likelihood, start, method="Nelder-Mead").x)
    return a, b


alpha, beta = fit_beta_prior(towns["conversions"], towns["users"])
towns["shrunk"] = (towns["conversions"] + alpha) / (towns["users"] + alpha + beta)

print(f"prior: Beta({alpha:.1f}, {beta:.1f}), mean {alpha / (alpha + beta):.1%}, worth {alpha + beta:.0f} pseudo-users")
print(f"implied spread of true rates: {np.sqrt(alpha * beta / ((alpha + beta)**2 * (alpha + beta + 1))):.3f}")
```

    prior: Beta(11.9, 143.0), mean 7.7%, worth 155 pseudo-users
    implied spread of true rates: 0.021

The fitted prior recovers the spread of the true rates from the noisy data alone, which is the key property of the method.
Here is what shrinkage does to every town:

<details class="code-fold">
<summary>Shrinkage chart</summary>

``` python
fig = go.Figure()
for column, name, color in [("rate", "Observed rate", "#636EFA"), ("shrunk", "Empirical Bayes estimate", "#00CC96")]:
    fig.add_trace(go.Scatter(
        x=towns["users"], y=towns[column], mode="markers", name=name,
        marker=dict(color=color, size=8, opacity=0.7, line=dict(color="#111111", width=1)),
        hovertemplate="users = %{x}<br>%{y:.1%}<extra>" + name + "</extra>",
    ))
fig.add_hline(y=overall, line=dict(color="white", width=1), annotation_text=f"overall {overall:.1%}")
fig.update_xaxes(type="log", title_text="Users in town (log scale)")
fig.update_yaxes(title_text="Conversion rate", tickformat=".0%", range=[0, 0.4])
fig.update_layout(
    title={"x": 0.5, "text": "Shrinkage pulls small towns towards the average"},
    template="plotly_dark",
    legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
);
```

</details>
{{< plotly obj=small-segments-shrinkage >}}

## Which fix to trust

One dataset proves nothing, so let's repeat the whole exercise many times: simulate a new set of towns, pick the top 10 with each method and score the picks against the truth, which we know in a simulation.
Two scores:

- **precision**: how many of the picks are among the true top 10 towns,
- **lift**: how much the true conversion rate of the picks exceeds the overall rate, which is what a lookalike audience actually gets.

``` python
def pick_top(scores, k=10):
    return np.argsort(-np.asarray(scores), kind="stable")[:k]


def evaluate(rng, k=10):
    data = simulate_towns(rng)
    users, conversions, truth = data["users"].values, data["conversions"].values, data["true_rate"].values
    rate = conversions / users
    a, b = fit_beta_prior(conversions, users)

    scores = {
        "Raw rate": rate,
        "Size cutoff": np.where(users >= coverage_cutoff(users), rate, -1),
        "Wilson bound": wilson_lower_bound(conversions, users),
        "Empirical Bayes": (conversions + a) / (users + a + b),
    }
    true_top = set(pick_top(truth, k))
    baseline = (truth * users).sum() / users.sum()

    return [
        {
            "method": method,
            "precision": len(true_top & set(picks)) / k,
            "lift": truth[picks].mean() / baseline - 1,
            "users in picks": users[picks].sum(),
        }
        for method, picks in ((m, pick_top(s, k)) for m, s in scores.items())
    ]


rng = np.random.default_rng(2026)
simulation = pd.DataFrame([row for _ in range(500) for row in evaluate(rng)])
summary = simulation.groupby("method", sort=False).mean()
summary.style.format({"precision": "{:.0%}", "lift": "{:+.0%}", "users in picks": "{:,.0f}"})
```

<style type="text/css">
</style>

|                 | precision | lift | users in picks |
|-----------------|-----------|------|----------------|
| method          |           |      |                |
| Raw rate        | 5%        | +14% | 89             |
| Size cutoff     | 18%       | +55% | 16,045         |
| Wilson bound    | 28%       | +49% | 8,438          |
| Empirical Bayes | 31%       | +62% | 12,345         |

<details class="code-fold">
<summary>Lift distribution chart</summary>

``` python
colors = ["#EF553B", "#AB63FA", "#636EFA", "#00CC96"]

fig = go.Figure()
for method, color in zip(summary.index, colors):
    fig.add_trace(go.Box(
        y=simulation.loc[simulation["method"] == method, "lift"], name=method,
        marker_color=color, line=dict(width=2), boxmean=True,
        hovertemplate="%{y:+.0%}<extra>" + method + "</extra>",
    ))
fig.update_yaxes(title_text="True lift of the top 10 over the overall rate", tickformat="+.0%")
fig.update_layout(
    title={"x": 0.5, "text": "How good are the picks, 500 simulations"},
    template="plotly_dark", showlegend=False,
);
```

</details>
{{< plotly obj=small-segments-simulation >}}

Empirical Bayes wins on both scores: its picks convert about 62% above the average, against 55% for the size cutoff and 49% for the Wilson bound, and it finds the largest share of the true top 10.
A few observations:

- **The raw ranking is barely better than random.** It picks tiny towns, and their true rates are close to the average.
- **Precision is low for every method, and that's not a flaw of the methods.** Many of the truly best towns are small ones, and with a dozen users nobody can tell a great town from a lucky one.
  The question a method can actually answer is *which towns are reliably good*, and that's what the lift measures.
- **The cutoff and the Wilson bound fail in opposite directions.** The cutoff never looks at small towns, so it misses every good town below the threshold and has the lowest precision of the three fixes.
  The Wilson bound looks at every town, but its penalty depends only on the size of the town, it knows nothing about the others.
  Remember the town with 2 conversions out of 3 users: Wilson gives it 21%, above any real town in this data.
  Empirical Bayes knows that true rates rarely stray more than a few points from 8%, and gives the same town 9%.
  So lucky small towns sneak into the Wilson picks and drag its lift down.
- **Empirical Bayes gets the best of both.** It uses every town, but trusts each one only as much as its size allows.

## A note on "significant" towns

A tempting shortcut is to test every town against the average and keep the significant ones.
With 800 towns and $\alpha = 0.05$ you get about 40 false discoveries even if all towns are identical, it's the multiple comparisons problem at scale.
The usual corrections, Bonferroni or [Dunnett's](../dunnett-correction/) for comparisons with a control, keep the false positives under control but are very conservative with hundreds of tests, and they answer a different question anyway: *is this town different*, not *which towns are the best*.
For ranking, shrinkage is the better tool.

## Conclusion

Ranking segments by their raw rate ranks noise.
Start with the funnel plot, it shows at a glance how much of the spread is real and which segments stand out for a reason.

If you need something simple and easy to explain, a size cutoff chosen by user coverage gets you most of the way.
If you can afford ten lines of code, empirical Bayes shrinkage is better: it uses every segment, needs no threshold, and the fitted prior tells you how different the segments really are.
As a bonus, each segment gets a full posterior, $Beta(x + \alpha, n - x + \beta)$, so credible intervals come for free.

The Wilson lower bound, popular in "sort by rating" features, judges every segment in isolation, and here its picks were the weakest of the three on average.

## References

1.  Spiegelhalter, D. J. (2005). [Funnel plots for comparing institutional performance](https://doi.org/10.1002/sim.1970). Statistics in Medicine, 24(8), 1185-1202.
2.  Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. Journal of the American Statistical Association, 22(158), 209-212.
3.  Efron, B., Morris, C. (1975). Data analysis using Stein's estimator and its generalizations. Journal of the American Statistical Association, 70(350), 311-319.
4.  Robinson, D. (2017). [Introduction to Empirical Bayes: Examples from Baseball Statistics](http://varianceexplained.org/r/empirical-bayes-book/).
