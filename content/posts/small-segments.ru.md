---
title: 'Ранжирование маленьких сегментов: почему в вашем топ-10 городов по паре пользователей'
author: "Никита Подложный"
summary: >-
  Отсортируйте сегменты по конверсии — и наверху окажутся крошечные.
  Воронкообразный график показывает почему, а симуляция сравнивает три решения:
  отсечение по размеру, нижнюю границу Уилсона и сжатие методом эмпирического
  Байеса.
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


## Введение

Запрос, который в том или ином виде видел каждый аналитик: *«Какие города лучше всего конвертируются? Хотим взять их как основу для lookalike-аудиторий»*.
То же самое с лендингами, рекламными креативами, менеджерами по продажам или категориями товаров — со всем, у чего длинный хвост маленьких сегментов.

Очевидный ответ — сгруппировать по городу, посчитать конверсию и отсортировать.
И он неверен: верх списка забит городами с парой пользователей, где одна конверсия из 3 посетителей даёт «конверсию» 33%.
Через неделю наверху окажется другой набор крошечных городов.

В этом посте я показываю, почему так происходит, и сравниваю три практических решения на симулированных данных, где истинная конверсия каждого города известна:

1.  отсечение по минимальному размеру,
2.  ранжирование по нижней границе доверительного интервала Уилсона,
3.  сжатие (shrinkage) методом эмпирического Байеса.

<details class="code-fold">
<summary>Импорты</summary>

``` python
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.optimize import minimize
from scipy.stats import betabinom, norm
```

</details>

## Данные

Реальные размеры городов сильно скошены: несколько крупных городов дают тысячи пользователей, а большинство — по паре десятков.
Логнормальное распределение хорошо воспроизводит такую форму.
Кроме того, у каждого города своя истинная конверсия из бета-распределения с центром около 8%, так что различия между городами настоящие, но умеренные.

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

Теперь наивный рейтинг:

<details class="code-fold">
<summary>Сырой топ-10</summary>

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

У восьми из десяти городов в топе меньше 20 пользователей, а их истинная конверсия в среднем около 10% — совсем не наблюдаемые 21–33%.
Некоторые из них действительно хорошие города, но рейтинг не может отличить их от просто везучих.
Рейтинг ранжирует шум, а не города.

## Воронкообразный график

Картинка, на которой проблема видна сразу, — **воронкообразный график (funnel plot)**: конверсия каждого сегмента в зависимости от его размера, с контрольными границами вокруг общей конверсии $\bar p$.
Если бы у всех городов была одинаковая истинная конверсия, 95% из них попали бы в $\bar p \pm 1.96 \sqrt{\bar p (1 - \bar p) / n}$, а 99.8% — в границы с $3.09$ вместо $1.96$.

<details class="code-fold">
<summary>Воронкообразный график</summary>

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

Вся история — в форме воронки: чем меньше город, тем шире разброс, и всё из-за выборочного шума.
Наивный топ-10 сидит в широком раструбе воронки.
А по-настоящему интересные города — те, что *за границами справа*: достаточно крупные, чтобы им доверять, и при этом далеко от среднего.

Какая часть разброса реальна? Наблюдаемое стандартное отклонение конверсий по городам — смесь истинных различий и шума:

<details class="code-fold">
<summary>Наблюдаемый и истинный разброс</summary>

``` python
print(f"standard deviation of observed rates: {towns['rate'].std():.3f}")
print(f"standard deviation of true rates:     {towns['true_rate'].std():.3f}")
```

</details>

    standard deviation of observed rates: 0.046
    standard deviation of true rates:     0.022

Большая часть того, что мы видим, — шум: наблюдаемый разброс вдвое больше истинного, то есть примерно три четверти дисперсии между городами — выборочный шум.
Если нужен формальный ответ на вопрос «различаются ли города вообще», это тест однородности таблицы сопряжённости, о котором я писал в [посте про тесты однородности](../contingency-test/). Но здесь полезнее вопрос, *какие именно* города, а это уже задача ранжирования.

## Способ 1: отсечение по размеру

Самое распространённое решение — и то, которым я воспользовался в первый раз: выкинуть маленькие города.
Только порог не должен быть круглым числом, взятым с потолка; обоснованное правило — оставить как можно больше городов, потеряв не более 20% пользователей.
Сортируем города по размеру и ищем, где накопленная доля пользователей переходит через 80%:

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
<summary>Кривая покрытия</summary>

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

Вот и привлекательность, и проблема на одном графике: четыре города из пяти ушли, но большинство пользователей осталось.
Это просто и легко объяснить.
С другой стороны, порог всё равно произволен, города чуть выше него всё так же шумные, а маленький город никогда не попадёт в список, каким бы хорошим он ни был.

## Способ 2: нижняя граница Уилсона

Вместо того чтобы выбрасывать данные, ранжируем по пессимистичной оценке — нижней границе доверительного интервала, то есть «конверсии, которая у города почти наверняка не ниже этой».
Интервал Уилсона, в отличие от нормальной аппроксимации, хорошо ведёт себя при малых $n$ и конверсиях, близких к 0:

$$L = \frac{\hat p + \frac{z^2}{2n} - z \sqrt{\frac{\hat p (1 - \hat p)}{n} + \frac{z^2}{4 n^2}}}{1 + \frac{z^2}{n}}$$

При $z = 1.96$ город с 2 конверсиями из 3 пользователей получает $L = 21\%$, а город с 200 из 1 000 — $L = 18\%$: большая выборка здесь всё ещё проигрывает единичному случаю, хотя и совсем чуть-чуть.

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

## Способ 3: сжатие методом эмпирического Байеса

Байесовский взгляд: ещё до данных конкретного города мы кое-что знаем — в целом города конвертируются около 8% и редко уходят далеко от этого.
Закодируем это знание как априорное распределение $Beta(\alpha, \beta)$, и апостериорное среднее конверсии города станет

$$\hat p_{EB} = \frac{x + \alpha}{n + \alpha + \beta}$$

Априорное распределение работает как $\alpha + \beta$ псевдопользователей со средней конверсией, добавленных к каждому городу.
Город с 3 пользователями почти не отходит от среднего, город с 5 000 пользователей сохраняет свою конверсию.
Если пара «бета — биномиальное» для вас в новинку, введение есть в [посте про байесовские A/B-тесты](../bayesian-test/).

Откуда «эмпирический»: $\alpha$ и $\beta$ не угадываются, а оцениваются сразу по всем городам — максимизацией бета-биномиального правдоподобия наблюдаемых конверсий.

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

Подобранное априорное распределение восстанавливает разброс истинных конверсий по одним только шумным данным — это ключевое свойство метода.
Вот что сжатие делает с каждым городом:

<details class="code-fold">
<summary>График сжатия</summary>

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

## Какому способу доверять

Один датасет ничего не доказывает, поэтому повторим всё упражнение много раз: симулируем новый набор городов, выбираем топ-10 каждым методом и оцениваем выбор по истине, которую в симуляции мы знаем.
Две оценки:

- **precision (точность)**: сколько выбранных городов входят в настоящий топ-10,
- **lift (прирост)**: насколько истинная конверсия выбранных городов выше общей — именно это и получит lookalike-аудитория.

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
<summary>График распределения прироста</summary>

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

Эмпирический Байес выигрывает по обеим оценкам: его города конвертируются примерно на 62% выше среднего — против 55% у отсечения по размеру и 49% у границы Уилсона, — и он находит наибольшую долю настоящего топ-10.
Несколько наблюдений:

- **Сырой рейтинг едва лучше случайного.** Он выбирает крошечные города, а их истинная конверсия близка к средней.
- **Точность у всех методов низкая, и это не их недостаток.** Многие из действительно лучших городов маленькие, а по дюжине пользователей никто не отличит отличный город от везучего.
  Вопрос, на который метод может ответить, — *какие города стабильно хороши*, и именно это измеряет прирост.
- **Отсечение и граница Уилсона ошибаются в противоположные стороны.** Отсечение вообще не смотрит на маленькие города, поэтому пропускает все хорошие города ниже порога, и точность у него самая низкая из трёх способов.
  Граница Уилсона смотрит на все города, но её штраф зависит только от размера самого города — об остальных она ничего не знает.
  Вспомните город с 2 конверсиями из 3 пользователей: Уилсон даёт ему 21%, выше любого реального города в этих данных.
  Эмпирический Байес знает, что истинные конверсии редко отходят от 8% больше чем на несколько пунктов, и даёт тому же городу 9%.
  Вот везучие маленькие города и пробираются в выбор Уилсона, утягивая его прирост вниз.
- **Эмпирический Байес берёт лучшее от обоих.** Он использует все города, но доверяет каждому ровно настолько, насколько позволяет его размер.

## Пара слов о «значимых» городах

Соблазнительный короткий путь — протестировать каждый город против среднего и оставить значимые.
При 800 городах и $\alpha = 0.05$ вы получите около 40 ложных открытий, даже если все города одинаковые: это проблема множественных сравнений в полный рост.
Обычные поправки — Бонферрони или [Даннета](../dunnett-correction/) для сравнений с контролем — держат ложноположительные результаты под контролем, но на сотнях тестов очень консервативны, да и отвечают они на другой вопрос: *отличается ли этот город*, а не *какие города лучшие*.
Для ранжирования сжатие — инструмент получше.

## Заключение

Ранжируя сегменты по сырой конверсии, вы ранжируете шум.
Начните с воронкообразного графика: он с одного взгляда показывает, какая часть разброса реальна и какие сегменты выделяются не случайно.

Если нужно что-то простое и понятное, отсечение по размеру, подобранное по покрытию пользователей, даст большую часть результата.
Если можете позволить себе десять строк кода, сжатие методом эмпирического Байеса лучше: оно использует все сегменты, не требует порога, а подобранное априорное распределение показывает, насколько сегменты на самом деле различаются.
Бонусом каждый сегмент получает полное апостериорное распределение $Beta(x + \alpha, n - x + \beta)$, так что байесовские доверительные интервалы (credible intervals) достаются бесплатно.

Нижняя граница Уилсона, популярная в функциях «сортировки по рейтингу», оценивает каждый сегмент в отрыве от остальных, и здесь её выбор в среднем оказался слабейшим из трёх.

## Источники

1.  Spiegelhalter, D. J. (2005). [Funnel plots for comparing institutional performance](https://doi.org/10.1002/sim.1970). Statistics in Medicine, 24(8), 1185-1202.
2.  Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. Journal of the American Statistical Association, 22(158), 209-212.
3.  Efron, B., Morris, C. (1975). Data analysis using Stein's estimator and its generalizations. Journal of the American Statistical Association, 70(350), 311-319.
4.  Robinson, D. (2017). [Introduction to Empirical Bayes: Examples from Baseball Statistics](http://varianceexplained.org/r/empirical-bayes-book/).
