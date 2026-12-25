---
title: Значимость A/B-теста в BI-инструменте, где нет функции нормального распределения
author: "Никита Подложный"
summary: >-
  Tableau, ThoughtSpot, Looker Studio и BigQuery из коробки не умеют
  превращать z-статистику в p-value. А однострочная аппроксимация нормальной
  функции распределения умеет — разбираем, насколько она точна, и даём готовые
  формулы.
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


## Введение

Рано или поздно каждый аналитик получает такую просьбу: *«А можно прямо на дашборде видеть, значим тест или нет?»*
Данные уже есть — пользователи и конверсии по вариантам, а z-тест для двух долей — это несколько строк арифметики.
Подвох в самом последнем шаге: чтобы превратить z-статистику в p-value, нужна функция стандартного нормального распределения $\Phi$, а во многих BI-инструментах её просто нет.

Впервые я упёрся в эту стену в ThoughtSpot.
Обходным путём стала «лесенка» из условий, сгенерированная на Python: длинная формула `if ... else if ...`, сопоставляющая пороги z-статистики и p-value.
Она работала, но это была простыня текста, которую никто не мог проверить, и различала она только область ниже $p = 0.01$.

Есть способ куда чище: аппроксимация $\Phi$ в явном виде, которой нужны только `exp`, `abs` и арифметика.
В этом посте я проверяю, насколько точны популярные аппроксимации, и даю формулы, которые можно вставить в SQL, Tableau, ThoughtSpot и Looker Studio.

### Каким инструментам это нужно

Я проверил официальные справочники функций (декабрь 2026):

| Инструмент | Встроенная нормальная функция распределения | Что есть вместо неё |
|:-----------------------|:-----------------------|:-----------------------|
| Excel, Google Sheets | `NORM.S.DIST(z, TRUE)` | не нужно |
| Power BI (DAX) | `NORM.S.DIST(z, TRUE)` | не нужно |
| Looker | `norm_s_dist(z, yes)`, только в табличных вычислениях | аппроксимация в мерах LookML |
| PostgreSQL | нет, но есть `erf` | $\Phi(z) = (1 + erf(z / \sqrt{2})) / 2$ |
| Tableau | нет | `EXP`, `SQRT`, `ABS`, `^` |
| ThoughtSpot | нет | `exp`, `sqrt`, `abs`, `pow` |
| BigQuery | нет | `EXP`, `SQRT`, `ABS` |
| Looker Studio | нет, и `EXP` тоже нет | `POWER(2.718281828459045, x)` |

Так что если ваш дашборд живёт в одной из четырёх нижних строк — читайте дальше.

## Тест

Для метрики конверсии, где в каждой группе $x$ сконвертировавшихся пользователей из $n$, классический z-тест для двух долей использует объединённую конверсию при нулевой гипотезе:

$$\hat p_A = \frac{x_A}{n_A}, \quad \hat p_B = \frac{x_B}{n_B}, \quad \hat p = \frac{x_A + x_B}{n_A + n_B}$$

$$Z = \frac{\hat p_B - \hat p_A}{\sqrt{\hat p (1 - \hat p) \left( \frac{1}{n_A} + \frac{1}{n_B} \right)}}, \qquad p = 2 \left( 1 - \Phi(|Z|) \right)$$

Для непрерывной метрики, например выручки на пользователя, BI-инструмент не может держать сырые значения в формуле, но три агрегата на группу у него есть всегда: `COUNT(x)`, `SUM(x)` и `SUM(x*x)`.
Этого достаточно для среднего и дисперсии, а значит, и для z-статистики Уэлча:

$$\bar x = \frac{\sum x}{n}, \quad s^2 = \frac{\sum x^2 - n \bar x^2}{n - 1}, \qquad Z = \frac{\bar x_B - \bar x_A}{\sqrt{s_A^2 / n_A + s_B^2 / n_B}}$$

При тысячах пользователей в группе t-распределение неотличимо от нормального, так что дело довершает та же $\Phi$.
Всё вплоть до $Z$ — арифметика, которую поддерживает любой инструмент; $\Phi$ — единственный недостающий кусок.

<details class="code-fold">
<summary>Импорты</summary>

``` python
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import norm
```

</details>

## Аппроксимация нормальной функции распределения

Три известные формулы в явном виде, все собраны из `exp` и арифметики:

1.  **Логистическая**, классика психометрики: $\Phi(z) \approx \frac{1}{1 + e^{-1.702 z}}$
2.  **Bowling et al. (2009)**, логистическая с кубическим членом: $\Phi(z) \approx \frac{1}{1 + e^{-0.07056 z^3 - 1.5976 z}}$, авторы приводят максимальную абсолютную ошибку $1.4 \cdot 10^{-4}$
3.  **Абрамовиц и Стиган, 26.2.17**: многочлен от $t = 1 / (1 + 0.2316419 |z|)$, умноженный на плотность нормального распределения, с ошибкой меньше $7.5 \cdot 10^{-8}$:

$$1 - \Phi(z) \approx \varphi(z) \left( b_1 t + b_2 t^2 + b_3 t^3 + b_4 t^4 + b_5 t^5 \right), \quad \varphi(z) = \frac{e^{-z^2 / 2}}{\sqrt{2 \pi}}$$

Обе логистические формы симметричны, поэтому двусторонний p-value записывается в одну строку:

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

p-value, от которых зависит решение, живут в хвосте, поэтому сначала посмотрим на привычные критические значения.

<details class="code-fold">
<summary>p-value в привычных критических точках</summary>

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

Простая логистическая формула выглядит изящно, но для принятия решений не годится: при $Z = 1.96$ она выдаёт $p = 0.069$, и все пограничные победители пропадают с дашборда.
Формула Боулинга точна при $\alpha = 0.05$ и ошибается на несколько процентов при $\alpha = 0.01$.
Абрамовиц — Стиган везде совпадает со scipy до пятого знака.

На графике ниже — относительная ошибка p-value на всём диапазоне.

<details class="code-fold">
<summary>График относительной ошибки</summary>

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

Можно спросить иначе: как часто аппроксимация меняет решение по сравнению с точным p-value?
Я сгенерировал миллион z-статистик из $N(0, 1.5^2)$ — смесь нулевых и умеренных эффектов, у которой много массы около критического значения, — и сравнил решения при $\alpha = 0.05$ и при строгом $\alpha = 0.001$.

<details class="code-fold">
<summary>Смена решений</summary>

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

Отсюда практическое правило:

- **Bowling et al.** для повседневного дашборда при $\alpha = 0.05$: одна строка, и лишь одно решение из десяти тысяч расходится с точным, да и то на третьем знаке p-value.
- **Вообще без p-value**, когда порог далеко в хвосте, например алерт на SRM (нарушение соотношения групп) при $p < 0.001$ или $\alpha$ с поправкой Бонферрони.
  Для фиксированного порога сравнивайте $|Z|$ с критическим значением — константой, посчитанной один раз, например $3.29$ для двустороннего $0.001$.

## Готовые формулы

Посчитать $Z$ — обычная арифметика, с которой любой инструмент справится стандартными агрегатами; не хватает только p-value.
Вот формула для столбца или вычисляемого поля с именем `Z` в синтаксисе каждого инструмента.

**SQL**, BigQuery, Redshift или любое другое хранилище:

``` sql
2 / (1 + exp(0.07056 * abs(z) * abs(z) * abs(z) + 1.5976 * abs(z))) as p_value
```

**Tableau**:

    2 / (1 + EXP(0.07056 * ABS([Z])^3 + 1.5976 * ABS([Z])))

**ThoughtSpot**, где формула может ссылаться на другую формулу по имени:

    2 / ( 1 + exp ( 0.07056 * pow ( abs ( z ) , 3 ) + 1.5976 * abs ( z ) ) )

**Looker Studio**, где нет `EXP`, но $e^x$ — это просто `POWER` с числом Эйлера в основании:

    2 / (1 + POWER(2.718281828459045, 0.07056 * POWER(ABS(Z), 3) + 1.5976 * ABS(Z)))

SQLite идёт в комплекте с Python, так что запустим SQL-версию на симулированном эксперименте и сравним со scipy.

<details class="code-fold">
<summary>SQL-формула на симулированном эксперименте</summary>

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

Результат намеренно пограничный, прямо на пороге 5%, и однострочная формула совпадает со scipy до четвёртого знака.

## Не только p-value

Когда с p-value разобрались, остальная часть приличной карточки эксперимента — обычная арифметика.

**Доверительный интервал для разности.** Для интервала берите необъединённую стандартную ошибку, а критическое значение — константа, $1.96$ для 95%:

$$\hat p_B - \hat p_A \pm 1.96 \sqrt{\frac{\hat p_A (1 - \hat p_A)}{n_A} + \frac{\hat p_B (1 - \hat p_B)}{n_B}}$$

**Относительный прирост.** Заказчики хотят видеть «+7%», а не «+0.7 п. п.».
Если поделить интервал выше на $\hat p_A$, теряется неопределённость знаменателя, а на маленьких выборках она заметна.
Правильный интервал даёт дельта-метод, и это всё ещё арифметика — формулу см. в [посте про дельта-метод](../delta-method/).

**SRM.** Если сплит был 50/50, число пользователей в A распределено биномиально, так что

$$Z_{SRM} = \frac{n_A - n_B}{\sqrt{n_A + n_B}}$$

Обычный порог алерта — $p < 0.001$, далеко в хвосте, где однострочная формула ошибается примерно на 16%, поэтому здесь вместо p-value сравнивайте $|Z_{SRM}|$ с $3.29$.

<details class="code-fold">
<summary>Проверка SRM на симулированном эксперименте</summary>

``` python
z_srm = (n_a - n_b) / np.sqrt(n_a + n_b)
print(f"users A = {n_a}, users B = {n_b}, Z = {z_srm:.3f}, alarm: {abs(z_srm) > 3.29}")
print(f"for reference, the exact SRM p-value is {p_exact(z_srm):.3f}")
```

</details>

    users A = 20079, users B = 19921, Z = 0.790, alarm: False
    for reference, the exact SRM p-value is 0.430

## Ловушки, которые формула не исправит

Колонка со значимостью на дашборде — это удобно, но она же делает несколько ошибок очень лёгкими:

1.  **Подглядывание (peeking).** Дашборд обновляется каждый день, и кто-нибудь остановит тест в первое же утро, когда ячейка позеленеет.
    Если каждый день смотреть на p-value для фиксированного горизонта, доля ложноположительных результатов в разы превышает номинальный $\alpha$.
    Либо показывайте вердикт только после того, как набран запланированный размер выборки, либо заранее посчитайте границы группового последовательного теста и сравнивайте $Z$ с ними, как описано в [гайде по последовательному тестированию](../sequential-testing/).
2.  **Много вариантов, много метрик.** Десять метрик при $\alpha = 0.05$ дают 40% вероятности хотя бы одного ложного победителя.
    Корректируйте порог: для нескольких вариантов против одного контроля самый мощный вариант — [поправка Даннета](../dunnett-correction/), а со скорректированным $\alpha$ вы снова в хвосте, так что сравнивайте $|Z|$ со скорректированным критическим значением.
3.  **Единица анализа.** Формулы выше предполагают одну строку на пользователя.
    Конверсия на сессию или выручка на заказ — это ratio-метрики, наблюдения в них не независимы, и дисперсию нужно считать через [линеаризацию](../linearization/) или дельта-метод, иначе p-value будут слишком оптимистичными.
4.  **Снижение дисперсии.** p-value в BI — самый простой, без [CUPED](../cuped/), так что он будет менее чувствительным, чем анализ в вашей платформе экспериментов.
    Это инструмент мониторинга, а финальные итоги всё равно заслуживают нормального ноутбука.

## Заключение

Отсутствие нормальной функции распределения — не повод городить таблицу соответствий или выгружать данные в эксель.
Одна строка, $p \approx 2 / (1 + e^{0.07056 |Z|^3 + 1.5976 |Z|})$, даёт p-value с точностью до третьего знака в любом инструменте, где есть `exp`, а для порогов далеко в хвосте с задачей справляется заранее посчитанное критическое значение, безо всякого p-value.
Только помните: p-value, до которого всегда одно обновление, провоцирует подглядывание, так что решите, когда будете смотреть, ещё до старта теста.

## Источники

1.  Bowling, S. R., Khasawneh, M. T., Kaewkuekool, S., Cho, B. R. (2009). [A logistic approximation to the cumulative normal distribution](https://www.jiem.org/index.php/jiem/article/view/60). Journal of Industrial Engineering and Management, 2(1), 114-127.
2.  Abramowitz, M., Stegun, I. A. (1964). Handbook of Mathematical Functions, формула 26.2.17.
3.  [Справочник функций формул ThoughtSpot](https://docs.thoughtspot.com/cloud/latest/formula-reference)
4.  [Числовые функции Tableau](https://help.tableau.com/current/pro/desktop/en-us/functions_functions_number.htm)
5.  [Список функций Looker Studio](https://support.google.com/looker-studio/table/6379764)
