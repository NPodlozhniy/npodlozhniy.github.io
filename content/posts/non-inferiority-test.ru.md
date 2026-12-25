---
title: Тесты на превосходство и на не меньшую эффективность в A/B-тестировании
author: "Никита Подложный"
summary: >-
  Не каждый эксперимент должен показать улучшение — иногда достаточно доказать,
  что вы ничего не испортили. Практическое руководство по дизайну тестов на не
  меньшую эффективность (non-inferiority).
date: '2025-12-11'
format:
  hugo-md:
    output-file: non-inferiority-test.md
    html-math-method: katex
    code-fold: true
jupyter: python3
execute:
  enabled: true
  cache: true
tags:
  - ab-testing
  - hypothesis-testing
  - sample-size
categories:
  - posts
---


<!--
<script src="https://cdn.jsdelivr.net/npm/requirejs@2.3.6/require.min.js" integrity="sha384-c9c+LnTbwQ3aujuU7ULEPVvgLs+Fn6fJUvIGTsuu1ZcCf11fiEubah0ttpca4ntM sha384-6V1/AdqZRWk1KAlWbKBlGhN7VG4iE/yAZcO6NZPMF8od0vukrvr0tg4qY6NSrItx" crossorigin="anonymous"></script>
<script src="https://cdn.jsdelivr.net/npm/jquery@3.5.1/dist/jquery.min.js" integrity="sha384-ZvpUoO/+PpLXR1lu4jmpXWu80pZlYUAfxl5NsBMWOEPSjUn/6Z/hRTt8+pR6L4N2" crossorigin="anonymous" data-relocate-top="true"></script>
<script type="application/javascript">define('jquery', [],function() {return window.jQuery;})</script>
-->


## Введение

Большинство A/B-тестов в HomeBuddy отвечают на вопрос *«лучше ли новый вариант?»* — это **тест на превосходство** (superiority).
Но иногда вопрос другой: мы хотим выкатить изменение ради экономии, производительности или по архитектурным причинам, и нам нужно убедиться, что оно **не ухудшает** ключевую метрику больше чем на допустимую величину.
Это **тест на не меньшую эффективность** (non-inferiority).

Разница не косметическая — она меняет нулевую гипотезу, статистику критерия и, что особенно важно, **формулу размера выборки**.
Если использовать дизайн теста на превосходство там, где на самом деле нужен non-inferiority, получится либо тест с недостаточной мощностью (слишком мало пользователей для заданной границы), либо неправильно откалиброванный (не та нулевая гипотеза).

## Постановка задачи

Пусть $\mu_E$ и $\mu_C$ — истинные средние в экспериментальной и контрольной группах соответственно.
Оба типа тестов проверяют утверждение о $\mu_E - \mu_C$, но различаются тем, что пытаются доказать.

**Тест на превосходство**

$$H_0: \mu_E - \mu_C \le 0 \quad \text{vs} \quad H_1: \mu_E - \mu_C > 0$$

Отвергнуть $H_0$ — значит показать, что тестовый вариант строго лучше контроля.

**Тест на не меньшую эффективность**

$$H_0: \mu_E - \mu_C \le -\Delta \quad \text{vs} \quad H_1: \mu_E - \mu_C > -\Delta$$

где $\Delta > 0$ — **граница не меньшей эффективности** (non-inferiority margin), то есть наибольшее ухудшение, с которым вы готовы мириться.
Отвергнуть $H_0$ — значит показать, что тестовый вариант хуже контроля не больше чем на $\Delta$.

## Сравнение бок о бок

| Характеристика | Тест на превосходство | Тест на не меньшую эффективность |
|:-----------------------|:-----------------------|:-----------------------|
| **Цель** | Доказать $\mu_E > \mu_C$ | Доказать $\mu_E \ge \mu_C - \Delta$ |
| **Нулевая гипотеза** | $\mu_E - \mu_C \le 0$ | $\mu_E - \mu_C \le -\Delta$ |
| **Альтернатива** | $\mu_E - \mu_C > 0$ | $\mu_E - \mu_C > -\Delta$ |
| **Тип теста** | Двусторонний (обычно) | Односторонний (всегда) |
| **Центр нулевой гипотезы** | $0$ | $-\Delta$ |
| **Статистика критерия** | $Z = \dfrac{(\bar x_E - \bar x_C) - 0}{SE}$ | $Z = \dfrac{(\bar x_E - \bar x_C) - (-\Delta)}{SE}$ |
| **Ключевой параметр** | $\delta$ (MDE) | $\Delta$ (граница) |
| **Размер выборки** | См. ниже | См. ниже |

## Формулы размера выборки

Пусть $\sigma^2$ — общая дисперсия, $\alpha$ — уровень значимости, а $1-\beta$ — желаемая мощность.

**Превосходство** (двусторонний тест, обнаруживает эффект $\delta$):

$$ n \approx \frac{\left(Z_{1-\alpha/2} + Z_{1-\beta}\right)^2 \cdot 2\sigma^2}{\delta^2} $$

**Не меньшая эффективность** (односторонний тест, с ожидаемым истинным эффектом $\delta_{\text{ant}}$):

$$ n \approx \frac{\left(Z_{1-\alpha} + Z_{1-\beta}\right)^2 \cdot 2\sigma^2}{(\Delta - \delta_{\text{ant}})^2} $$

Обычно предполагают $\delta_{\text{ant}} = 0$ (истинной разницы нет), и тогда знаменатель упрощается до $\Delta^2$.

**Главное:** в формуле для non-inferiority используется **одностороннее** критическое значение $Z_{1-\alpha}$ (а не $Z_{1-\alpha/2}$), а эффект в знаменателе — это граница $\Delta$, а не MDE $\delta$.
Поэтому при одинаковом размере эффекта ($\Delta = \delta$) тесту на не меньшую эффективность нужно **меньше** пользователей: примерно на 21% меньше при $\alpha = 0.05$ и мощности 80%, как показывает калькулятор ниже. Подвох в том, что границу обычно задают жёстче, чем MDE, а раз $n \propto 1/\Delta^2$, уменьшение границы вдвое увеличивает выборку в четыре раза.

<details class="code-fold">
<summary>Калькулятор размера выборки</summary>

``` python
from scipy.stats import norm
import numpy as np


def n_superiority(delta, sigma2, alpha=0.05, power=0.8):
    """Per-group sample size for a two-sided superiority test."""
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return int(np.ceil(z**2 * 2 * sigma2 / delta**2))


def n_non_inferiority(margin, sigma2, alpha=0.05, power=0.8, anticipated_delta=0.0):
    """Per-group sample size for a one-sided non-inferiority test."""
    z = norm.ppf(1 - alpha) + norm.ppf(power)
    return int(np.ceil(z**2 * 2 * sigma2 / (margin - anticipated_delta)**2))


# Example: conversion rate ~ 20%, margin / MDE = 1 pp
p = 0.20
sigma2 = p * (1 - p)
effect = 0.01  # 1 percentage point

n_sup  = n_superiority(effect, sigma2)
n_ni   = n_non_inferiority(effect, sigma2)

print(f'Conversion rate: {p:.0%},  effect / margin: {effect:.1%}')
print(f'Superiority   n per group: {n_sup:>8,}')
print(f'Non-inferiority n per group: {n_ni:>8,}')
```

</details>

    Conversion rate: 20%,  effect / margin: 1.0%
    Superiority   n per group:   25,117
    Non-inferiority n per group:   19,785

<details class="code-fold">
<summary>Сравнение для разных границ и конверсий</summary>

``` python
import pandas as pd

rows = []
for p in [0.05, 0.10, 0.20]:
    for margin_pct in [0.01, 0.02, 0.05]:
        s2 = p * (1 - p)
        rows.append({
            'Baseline p': f'{p:.0%}',
            'Margin': f'{margin_pct:.0%}',
            'Superiority n': n_superiority(margin_pct, s2),
            'Non-inferiority n': n_non_inferiority(margin_pct, s2),
        })

pd.DataFrame(rows).set_index(['Baseline p', 'Margin'])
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

<table class="dataframe" data-quarto-postprocess="true" data-border="1">
<thead>
<tr style="text-align: right;">
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th">Superiority n</th>
<th data-quarto-table-cell-role="th">Non-inferiority n</th>
</tr>
<tr>
<th data-quarto-table-cell-role="th">Baseline p</th>
<th data-quarto-table-cell-role="th">Margin</th>
<th data-quarto-table-cell-role="th"></th>
<th data-quarto-table-cell-role="th"></th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="3" data-quarto-table-cell-role="th" data-valign="top">5%</td>
<td data-quarto-table-cell-role="th">1%</td>
<td>7457</td>
<td>5874</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">2%</td>
<td>1865</td>
<td>1469</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">5%</td>
<td>299</td>
<td>235</td>
</tr>
<tr>
<td rowspan="3" data-quarto-table-cell-role="th" data-valign="top">10%</td>
<td data-quarto-table-cell-role="th">1%</td>
<td>14128</td>
<td>11129</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">2%</td>
<td>3532</td>
<td>2783</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">5%</td>
<td>566</td>
<td>446</td>
</tr>
<tr>
<td rowspan="3" data-quarto-table-cell-role="th" data-valign="top">20%</td>
<td data-quarto-table-cell-role="th">1%</td>
<td>25117</td>
<td>19785</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">2%</td>
<td>6280</td>
<td>4947</td>
</tr>
<tr>
<td data-quarto-table-cell-role="th">5%</td>
<td>1005</td>
<td>792</td>
</tr>
</tbody>
</table>

</div>

## Когда что использовать

**Тест на превосходство нужен, когда:**
- Вы ожидаете, что новый вариант улучшит метрику, и хотите это доказать.
- Выкатывать изменение, которое на самом деле не помогает, дорого, поэтому нужно доказать улучшение, а не только отсутствие вреда.

**Тест на не меньшую эффективность нужен, когда:**
- Вы выкатываете изменение не ради метрик (производительность, стоимость, техдолг) и вам нужно подтвердить, что регрессии нет.
- Вы заменяете старый компонент, и новый должен быть равноценным, а не лучше.
- Вы хотите убрать фичу и должны доказать, что её удаление не ухудшает ключевые метрики.

Частая ошибка — провести тест на превосходство и считать незначимый результат доказательством не меньшей эффективности. Это не так.
«Мы не смогли обнаружить разницу» — не то же самое, что «мы доказали, что существенной разницы нет».
Такую гарантию даёт только правильно спроектированный тест на не меньшую эффективность с заранее заданной границей.

## Заключение

Тесты на превосходство и на не меньшую эффективность отвечают на принципиально разные вопросы и требуют разных статистических дизайнов.
Выбрать правильный нужно до запуска эксперимента, а не после, — без этого корректных выводов не получить.

На практике в HomeBuddy тесты на не меньшую эффективность — это односторонние Z-тесты, где центром нулевой гипотезы служит граница.
Размер выборки рассчитывается от границы $\Delta$, а не от MDE, а для уровня значимости берётся одностороннее критическое значение $Z_{1-\alpha}$ вместо $Z_{1-\alpha/2}$.

## Источники

1.  [Тесты на не меньшую эффективность — руководство FDA](https://www.fda.gov/media/78504/download)
2.  [Тесты на превосходство, эквивалентность и не меньшую эффективность](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3418891/)
3.  [Размер выборки для исследований не меньшей эффективности](https://www.statmethods.net/stats/power.html)
