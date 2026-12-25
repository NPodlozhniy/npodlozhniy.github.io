---
title: Автоматизация AGILE A/B-тестов через Analytics Toolkit API
author: "Никита Подложный"
summary: >-
  Чтобы отправлять данные эксперимента из хранилища в Analytics Toolkit, хватит
  двадцати строк на Python. В ответ приходит решение, останавливать ли тест, но
  не его обоснование. Для чего хорош Data API, где его не хватает и как получить
  цифры самому.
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


## Предыстория

[Analytics Toolkit](https://www.analytics-toolkit.com/) — статистическая платформа для A/B-тестирования, известная прежде всего своим **AGILE** — реализацией группового последовательного тестирования.
Вы задаёте дизайн теста — уровень значимости, мощность и минимальный интересующий эффект, — а инструмент рассчитывает максимальный размер выборки, число промежуточных анализов и два набора границ: пересечение верхней останавливает тест по эффективности, нижней — по бесперспективности (futility).
Теория за этим та же, что и в [моём руководстве по последовательному тестированию](../sequential-testing/).

Сам инструмент надёжный, проблемой для нас был процесс вокруг него.
Каждую неделю кто-то должен был выгружать из хранилища пользователей и конверсии по вариантам и вбивать их в веб-интерфейс, тест за тестом.
Это чревато ошибками и не масштабируется, поэтому я решил разобраться с API.

## Три API, три тарифа

Согласно документации (проверял в декабре 2026 года), API всего три:

| API | Что делает | Тариф |
|:-----------------------|:-----------------------|:-----------------------|
| [Data API](https://www.analytics-toolkit.com/learning-center/how-to/custom-api-ab-test-data/) | Отправляет данные в существующий AGILE-тест и возвращает решение | Agency, Enterprise |
| [Setup API](https://www.analytics-toolkit.com/learning-center/how-to/ab-test-setup-api/) | Создаёт тесты программно | Enterprise |
| [Reporting API](https://www.analytics-toolkit.com/learning-center/how-to/ab-test-reporting-api/) | Возвращает статистику: прирост, p-value, доверительный интервал, границы | Enterprise |

Этот пост — про Data API, тот, что доступен на тарифе Agency: именно такой тариф был у нас.
Эндпоинт и хэш для аутентификации общие для всего аккаунта, их можно найти в разделе *Account \> Sources & APIs*.
Кроме того, у каждого теста есть свой ID, и тест принимает данные из API, только если при его создании источником данных был выбран «Analytics Toolkit API».

## Отправка данных

Полный справочник по запросам доступен внутри аккаунта.
Вот минимальная версия, которая у нас заработала, — для конверсионной метрики с любым числом групп, где группа 0 — контрольная:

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

А вот всё, что приходит в ответ, — из реального вызова для теста, который только что пересёк границу бесперспективности:

``` python
{'dataEntry': 'Success',
 'dataEntryMsg': 'Data for test NNNNN, batch 7 stored successfully.',
 'statCalc': 'Success',
 'testResult': 'StopFutility',
 'testWarning': ''}
```

Когда тест завершён, любая следующая отправка отклоняется:

``` python
{'error': 'A005',
 'msg': 'Invalid Test: The selected test has already ended. No further data will be accepted.'}
```

Обратите внимание на слово *batch* в сообщении.
В групповом последовательном дизайне каждая порция данных — это промежуточный анализ, поэтому отправлять данные нужно по расписанию анализов из дизайна, скажем, раз в неделю, а не по расписанию обновления вашего дашборда.

## Где он хорош

**Никакого ручного ввода.** Задача по расписанию, которая берёт данные из хранилища и отправляет накопленные числа по каждой группе, — это двадцать строк кода, и вместе с рутиной она убирает и ошибки копипасты.

**Алерты по решениям.** Ответ — это решение, поэтому он естественно превращается в уведомление: пишем в Slack, когда статус меняется с `ContinueSampling` на любой другой.
Отдельно стоит упомянуть `PendingAction`: он появляется, когда пересечена необязывающая (non-binding) граница бесперспективности. Данные говорят, что эффект вряд ли проявится, но остановка — это бизнес-решение, и посмотреть должен человек.

**Единый источник правды.** Решение для каждого теста принимает один и тот же движок по одному и тому же дизайну, а в аккаунте хранится лог последних вызовов и их результатов — удобно, когда кто-то спрашивает, почему тест остановили.

**Бесплатная проверка на адекватность.** При каждой отправке `testWarning` сообщает о проблемах вроде SRM (sample ratio mismatch, нарушение соотношения групп).

## Где его не хватает

**Он возвращает вердикт, а не цифры.** Ни p-value, ни оценки эффекта, ни доверительного интервала, ни границ.
Дашборд может сказать «продолжаем», но не может сказать, насколько тест близок к границе, а первый вопрос после «у нас победитель» — всегда «на сколько?», и этого числа в ответе нет.
Статистику отдаёт Reporting API — на тарифе Enterprise.

**Каждый тест проектируется вручную.** Без Setup API каждый эксперимент всё равно приходится создавать в интерфейсе, а для каждого нового дизайна — новой метрики или другого числа групп — конфигурацию нужно заново продумать и проверить.
Для нас это и стало решающим аргументом: раз тест всё равно настраивается вручную, скопировать числа в интерфейс — дело минуты, и автоматизация одного только ввода данных экономит немного.

**Это чёрный ящик для остального стека.** Решение нельзя воспроизвести в собственных отчётах, и ничто в вашем хранилище не знает, с какими границами сравнивается тест.

Так что если вам нужно только решение, Data API со своей задачей справляется.
Если же вашим дашбордам нужны цифры, либо переходите на Enterprise, либо считайте их сами — это проще, чем кажется.

## Считаем цифры сами

В основе AGILE — групповой последовательный тест с функциями расходования для обеих ошибок: ошибки I рода для границы эффективности и ошибки II рода для границы бесперспективности, как описано в [white paper AGILE](https://www.analytics-toolkit.com/pdf/Efficient_AB_Testing_in_Conversion_Rate_Optimization_-_The_AGILE_Statistical_Method_2017.pdf).
Такой же дизайн есть в [seqabpy](https://github.com/NPodlozhniy/seqabpy) — Python-библиотеке, которая выросла из моего исследования последовательного тестирования.
Конкретные функции расходования в вашем аккаунте могут отличаться, поэтому, если нужно совпасть с конкретным тестом, берите границы с экрана дизайна этого теста. Здесь же важно другое — как мало кода нужно, чтобы получить эти цифры.

``` python
#!pip install seqabpy
from seqabpy import gatsby
```

<details class="code-fold">
<summary>Импорты</summary>

``` python
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import norm
```

</details>

### Дизайн

Типичная настройка: односторонний тест с $\alpha = 0.05$ и мощностью 80%, чтобы обнаружить относительный прирост 10% при конверсии 10%, с пятью еженедельными анализами.
`calculate_sequential_bounds` возвращает границы бесперспективности и эффективности в z-шкале:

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

### Откуда берётся размер выборки

Границы заданы в z-шкале, поэтому от метрики они не зависят, а вот размер выборки — зависит.
Связывает их **дрейф**.

При $n$ пользователях в каждой группе и истинной разнице $\delta = p_B - p_A$ z-статистика распределена приблизительно нормально с единичной дисперсией и средним

$$E[Z] = \frac{\delta}{\sqrt{\sigma_A^2 / n + \sigma_B^2 / n}} = \frac{\delta \sqrt{n}}{\sqrt{\sigma_A^2 + \sigma_B^2}}, \qquad \sigma^2 = p (1 - p)$$

То есть среднее растёт как корень из размера выборки.
Если $N$ — максимальный размер выборки на группу, а $t_k = n_k / N$ — доля информации на просмотре $k$, то при альтернативе

$$Z_k \sim N(\eta \sqrt{t_k}, 1), \qquad \eta = \frac{\delta \sqrt{N}}{\sqrt{\sigma_A^2 + \sigma_B^2}}$$

Дрейф $\eta$ — это ожидаемое значение z-статистики на финальном анализе, если эффект реален.
Это свойство дизайна, и когда дрейф известен, размер выборки получается, если выразить из определения $N$:

$$N = \frac{\eta^2 \left( \sigma_A^2 + \sigma_B^2 \right)}{\delta^2}$$

Для теста с фиксированным горизонтом дрейф — привычное $\eta_0 = z_{1-\alpha} + z_{1-\beta}$: тест отвергает гипотезу при $Z > z_{1-\alpha}$, а при $Z \sim N(\eta_0, 1)$ это происходит с вероятностью $1 - \beta$.
Последовательному дизайну нужен дрейф побольше: на ранних просмотрах его границы эффективности выше $z_{1-\alpha}$, а тест с реальным эффектом иногда останавливается по бесперспективности.

**Как находится дрейф.** Границы бесперспективности строятся по функции расходования ошибки II рода $\beta(t)$ так же, как границы эффективности — по $\alpha(t)$:
граница $l_k$ подбирается так, чтобы при реальном эффекте вероятность впервые пересечь её на просмотре $k$ равнялась бюджету ошибки II рода на этом просмотре, $\beta(t_k) - \beta(t_{k-1})$.
Эти вероятности зависят от $\eta$, поэтому границы можно рассчитать только для заданного дрейфа, и алгоритм его ищет: `calculate_sequential_bounds` использует бисекцию между $\eta_0$ и $\sqrt{2} \eta_0$.
Если $\eta$ слишком мал, на последнем просмотре граница бесперспективности всё ещё ниже границы эффективности, и суммарная ошибка II рода больше $\beta$.
Если слишком велик, граница бесперспективности пересекает границу эффективности слишком рано.
Правильный дрейф — тот, при котором обе границы сходятся ровно на финальном анализе, $l_K = u_K$, а суммарная ошибка II рода в точности равна $\beta$.

**Почему дрейф можно восстановить по первой границе бесперспективности.** Функция возвращает границы, но не дрейф, так что его придётся восстановить.
На первом просмотре истории ещё нет: вероятность остановки по бесперспективности — это обычная одномерная нормальная вероятность, а не многомерная,

$$P(Z_1 < l_1) = \Phi \left( l_1 - \eta \sqrt{t_1} \right) = \beta(t_1)$$

поэтому для первой границы есть явная формула, $l_1 = \Phi^{-1}(\beta(t_1)) + \eta \sqrt{t_1}$, и из неё можно выразить дрейф:

$$\eta = \frac{l_1 - \Phi^{-1}(\beta(t_1))}{\sqrt{t_1}}$$

Начиная со второго просмотра каждая граница зависит от траекторий, переживших предыдущие просмотры, и явной формулы там нет — поэтому считывать дрейф удобнее всего именно с первой границы.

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

Коэффициент увеличения выборки $(\eta / \eta_0)^2$ зависит только от $\alpha$, $\beta$, числа просмотров и функций расходования, но не от метрики, так что его полезно знать для дизайнов, которыми вы пользуетесь чаще всего.

Проверим, что этот дрейф действительно даёт обещанные уровни ошибок.
В нормальном приближении z-статистики на просмотрах — это масштабированное броуновское движение, $Z_k = (W(t_k) + \eta t_k) / \sqrt{t_k}$, так что симулировать миллион траекторий дёшево:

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

Без эффекта тест останавливается по эффективности менее чем в 5% случаев — чуть реже $\alpha$, потому что следование границе бесперспективности только отнимает шансы отвергнуть гипотезу.
С дрейфом фиксированного теста мощность не дотягивает до 80%, а с восстановленным дрейфом попадает точно в цель.

Теперь размер выборки для относительного прироста 10% при конверсии 10%:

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

### Один тест, просмотр за просмотром

Теперь просимулируем один эксперимент с истинным приростом 12% и на каждом еженедельном просмотре посчитаем, какое решение принимает Data API, и всё, о чём он молчит:
z-статистику, расстояние до обеих границ, оценку эффекта и **повторную доверительную границу** (repeated confidence bound).

О последней стоит сказать пару слов.
Обычный 95% доверительный интервал, посчитанный на каждом просмотре, страдает от той же проблемы подглядывания (peeking), что и p-value.
Повторная граница использует вместо 1.645 границу эффективности $u_k$ текущего просмотра, $\hat p_B - \hat p_A - u_k \cdot SE$, и границы всех просмотров одновременно выполняются с уровнем доверия 95%.
Удобно, что тест останавливается по эффективности ровно тогда, когда эта нижняя граница пересекает ноль, — с точностью до разницы между объединённой и раздельной (pooled и unpooled) стандартной ошибкой.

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
<summary>График: z-статистика и границы</summary>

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

На первом просмотре прирост уже почти +10%, но $z = 1.16$ намного ниже границы эффективности 4.23.
На втором просмотре $z = 2.21$ прошёл бы наивный односторонний тест на уровне 5% — именно в такие моменты ежедневный p-value на дашборде приводит к слишком ранней остановке теста, — но дизайн требует 2.89, поэтому API продолжает отвечать `ContinueSampling`.
На третьем просмотре $z = 2.57$ пересекает 2.30, и ответ — `StopEfficacy`.

Вот здесь таблица и оправдывает своё существование.
Наблюдаемый прирост +12.5%, а повторная нижняя граница для разницы — всего +0.13 процентного пункта: изменение лучше контроля, но истинный эффект может оказаться намного меньше наблюдаемого.
Именно это число стоит поставить рядом со словом «победитель» в отчёте, и в ответе API его нет.
И помните, что эффект, наблюдаемый при ранней остановке, смещён вверх: тесту, который остановился рано, скорее всего, ещё и повезло сверх истинного эффекта.

### Работает ли это

Дизайн хорош ровно настолько, насколько хороши его уровни ошибок, поэтому, прежде чем доверять собственным цифрам, проверим их симуляцией: 100,000 A/A-тестов и 100,000 тестов с истинным приростом 10%, с остановкой на первой пересечённой границе.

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

Оба уровня ошибок там, где их обещал дизайн: 5% ложноположительных результатов, если игнорировать границу бесперспективности, чуть меньше, если ей следовать, и 80% мощности.
И та самая причина вообще связываться с последовательным тестированием: если следовать обеим границам, A/A-тест в среднем заканчивается после 7,400 пользователей на группу, а тест с реальным эффектом — после 9,500, против 11,618 у теста с фиксированным горизонтом и той же мощностью.

### Несколько расширений

- **Больше двух групп.** API принимает любое число пар `ss`/`e`, а статистика должна учитывать множественные сравнения с контролем — самый мощный способ это сделать даёт [поправка Даннета](../dunnett-correction/).
- **Интервал для относительного прироста.** Повторная граница выше — для абсолютной разницы, а для относительной стандартную ошибку даёт [дельта-метод](../delta-method/).
- **Тесты «не навреди».** Если цель — показать, что изменение не хуже, сдвиньте нулевую гипотезу на допустимый порог (margin), как описано в [посте про тест на не меньшую эффективность](../non-inferiority-test/); границы при этом не меняются.
- **Дашборды.** z-статистика и границы — это простая арифметика, так что они легко переносятся в BI-инструмент, а в [посте о значимости в BI-инструментах](../bi-significance/) показано, как получить там p-value без функции нормального распределения (normal CDF).

## Заключение

Analytics Toolkit Data API хорошо подходит для одной задачи: по расписанию подавать данные из хранилища в AGILE-тесты и присылать алерт, когда принято решение.
Это не статистический движок для остального стека: ответ — вердикт без цифр, а на тарифе Agency каждый тест по-прежнему проектируется вручную.

Если этого достаточно, двадцать строк на Python избавят от еженедельной копипасты.
Если нужны цифры, то границы и размер выборки группового последовательного дизайна — это несколько вызовов open-source библиотеки, а у самостоятельного расчёта есть бонус: вы видите и можете проверить каждое число, стоящее за решением.

## Источники

1.  [Analytics Toolkit: API для загрузки данных A/B-тестов](https://www.analytics-toolkit.com/learning-center/how-to/custom-api-ab-test-data/)
2.  [Analytics Toolkit: API для настройки A/B-тестов](https://www.analytics-toolkit.com/learning-center/how-to/ab-test-setup-api/) и [API для отчётов](https://www.analytics-toolkit.com/learning-center/how-to/ab-test-reporting-api/)
3.  Georgiev, G. Z. (2017). [Efficient A/B Testing in Conversion Rate Optimization: The AGILE Statistical Method](https://www.analytics-toolkit.com/pdf/Efficient_AB_Testing_in_Conversion_Rate_Optimization_-_The_AGILE_Statistical_Method_2017.pdf)
4.  Jennison, C., Turnbull, B. W. (2000). Group Sequential Methods with Applications to Clinical Trials. Chapman and Hall/CRC.
