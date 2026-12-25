---
title: Дельта-метод для ratio-метрик в A/B-тестах
author: "Никита Подложный"
summary: >-
  Корректная оценка дисперсии ratio-метрик дельта-методом — и почему наивные
  подходы незаметно ломают доверительные интервалы
date: '2024-07-31'
format:
  hugo-md:
    output-file: delta-method.md
    html-math-method: katex
    code-fold: true
jupyter: python3
execute:
  enabled: true
  cache: true
tags:
  - ab-testing
  - statistics
  - ratio-metrics
  - variance-reduction
categories:
  - posts
---


<!--
<script src="https://cdn.jsdelivr.net/npm/requirejs@2.3.6/require.min.js" integrity="sha384-c9c+LnTbwQ3aujuU7ULEPVvgLs+Fn6fJUvIGTsuu1ZcCf11fiEubah0ttpca4ntM sha384-6V1/AdqZRWk1KAlWbKBlGhN7VG4iE/yAZcO6NZPMF8od0vukrvr0tg4qY6NSrItx" crossorigin="anonymous"></script>
<script src="https://cdn.jsdelivr.net/npm/jquery@3.5.1/dist/jquery.min.js" integrity="sha384-ZvpUoO/+PpLXR1lu4jmpXWu80pZlYUAfxl5NsBMWOEPSjUn/6Z/hRTt8+pR6L4N2" crossorigin="anonymous" data-relocate-top="true"></script>
<script type="application/javascript">define('jquery', [],function() {return window.jQuery;})</script>
-->


## Введение

В HomeBuddy мы проводим десятки A/B-тестов, чтобы улучшить путь клиента по воронке онбординга.
Многие ключевые метрики у нас — **ratio-метрики**: средняя выручка на сессию, заказы на визит или любой пользовательский агрегат, где и числитель, и знаменатель меняются от пользователя к пользователю.
Если обращаться с такими метриками наивно — будто каждая строка это независимое наблюдение, — дисперсия получается заниженной, доверительные интервалы искусственно узкими, а доля ложноположительных результатов завышенной.

**Дельта-метод** даёт корректную асимптотическую дисперсию для любой непрерывно дифференцируемой функции случайных величин, и применить его к ratio-метрикам на удивление просто.

### Что понадобится

Предполагается, что читатель уверенно чувствует себя с Python и стандартными библиотеками для анализа данных.
Ноутбук написан на Python 3.11.4, и ему нужны только `numpy`, `scipy`, `pandas` и `plotly`.

## Постановка задачи

Рассмотрим метрику-отношение $R = X / Y$, где для каждого пользователя $i$:

- $X_i$ — суммарное значение некоторого события (например, выручка)
- $Y_i$ — число сессий

Есть три распространённых — но не одинаково корректных — способа оценить среднее такой метрики и его доверительный интервал:

**A. Среднее по строкам** — считаем каждую строку независимым наблюдением. Дисперсия занижается, потому что строки одного пользователя коррелируют.

**B. Наивное среднее по пользователям** — сворачиваем данные до одного значения на пользователя и берём выборочную дисперсию этих средних. Всё равно неправильно: среднее из пользовательских средних — не то же самое, что отношение сумм, а формула его дисперсии не учитывает изменчивость знаменателя.

**C. Дельта-метод** — считаем точную асимптотическую дисперсию $X/Y$, учитывая дисперсии $X$ и $Y$ и их ковариацию.

## Теория

Пусть $\hat\theta_n$ — последовательность случайных величин, сходящаяся по распределению:

$$ \hat{\theta}_n \xrightarrow{dist} \mathbb{N}(\theta_0, V/n) $$

Для непрерывно дифференцируемой функции $g: \mathbb{R} \to \mathbb{R}$ **дельта-метод** утверждает:

$$ g(\hat\theta_n) \xrightarrow{dist} \mathbb{N}\left(g(\theta_0), \left(\frac{dg}{d\theta}\right)^2_{\theta_0} \cdot \frac{V}{n}\right) $$

**Набросок доказательства:** по теореме о среднем $\exists \bar\theta$ между $\hat\theta_n$ и $\theta_0$, такое что

$$ g(\hat\theta_n) - g(\theta_0) = \left(\frac{dg}{d\theta}\right)_{\bar\theta} \cdot (\hat\theta_n - \theta_0) $$

Поскольку $\hat\theta_n \xrightarrow{\mathbb{P}} \theta_0$, то и $\bar\theta \xrightarrow{\mathbb{P}} \theta_0$. По теореме о непрерывном отображении и теореме Слуцкого произведение сходится по распределению, откуда

$$ g(\hat\theta_n) - g(\theta_0) \xrightarrow{dist} \mathbb{N}\left(0, \left(\frac{dg}{d\theta}\right)^2_{\theta_0} \cdot \frac{V}{n}\right) $$

### Применение к ratio-метрикам

Для $R = X/Y$ асимптотическая дисперсия выборочного отношения $\bar R = \bar X / \bar Y$ равна:

$$ \mathbb{D}\bar{R} = \left(\frac{\bar{X}}{\bar{Y}}\right)^2 \cdot \left(\frac{\mathbb{D}\bar{X}}{\bar{X}^2} + \frac{\mathbb{D}\bar{Y}}{\bar{Y}^2} - 2\frac{\mathrm{cov}(\bar{X}, \bar{Y})}{\bar{X} \cdot \bar{Y}} \right) $$

где

$$ \mathrm{cov}(\bar{X}, \bar{Y}) = \frac{\sum_{i=1}^N(X_i - \bar{X})(Y_i - \bar{Y})}{N(N - 1)} $$

Для этой формулы нужны всего три агрегата на пользователя — $\sum X_i$, $\sum Y_i$, $\sum X_i Y_i$, — так что она легко параллелится в любом SQL или распределённой вычислительной среде.

<details class="code-fold">
<summary>Реализация класса RatioXY</summary>

``` python
import numpy as np
import scipy.stats as sts


class RatioXY:
    """Confidence interval for a ratio metric X/Y using the Delta Method."""

    def __init__(self, X, Y):
        self.n = len(X)
        self.X_mean = np.mean(X)
        self.Y_mean = np.mean(Y)
        self.X_var = np.var(X, ddof=1)
        self.Y_var = np.var(Y, ddof=1)
        self.XY_cov = np.cov(X, Y, bias=False)[0][1]

    def ratio_variance(self):
        return self.X_mean**2 / self.Y_mean**2 * (
            self.X_var / self.X_mean**2
            + self.Y_var / self.Y_mean**2
            - 2 * self.XY_cov / (self.X_mean * self.Y_mean)
        )

    def bias_correction(self):
        return 1 / self.n * (
            self.Y_var * self.X_mean / self.Y_mean**3
            - self.XY_cov / self.Y_mean**2
        )

    def point_estimate(self, bias=False):
        bc = self.bias_correction() if bias else 0
        return self.X_mean / self.Y_mean + bc

    def deltaci(self, alpha=0.05, bias=False, two_sided=True):
        pest = self.point_estimate(bias=bias)
        vest = self.ratio_variance()
        z = sts.norm.ppf(1 - alpha / 2) if two_sided else sts.norm.ppf(1 - alpha)
        return pest + np.array([-1, 1]) * z * np.sqrt(vest / self.n)
```

</details>

## Синтетические данные

Симулируем датасет, в котором у каждого пользователя разное число сессий, а метрика в каждой сессии распределена логнормально.
Логнормальное распределение похоже на реальные данные о выручке: тяжёлый правый хвост, все значения положительные.
Но пользователи не взаимозаменяемы: у каждого своё типичное значение $u_i$, а более активные пользователи ещё и чаще возвращаются, поэтому сессии одного пользователя коррелированы:

$$ m_{ij} = 100 + u_i \cdot e^{Z_{ij}}, \quad u_i \sim \mathrm{LogNormal}(0, 0.3^2), \quad Z_{ij} \sim \mathbb{N}(0, 1) $$

где вероятность того, что сессия принадлежит пользователю $i$, пропорциональна $u_i$.

<details class="code-fold">
<summary>Генерация синтетических данных</summary>

``` python
import pandas as pd
import hashlib


def generate_samples(n_users, n_samples, seed=2023):
    rng = np.random.default_rng(seed)
    # every user has their own typical value, and heavier users have more sessions
    user_effect = rng.lognormal(mean=0, sigma=0.3, size=n_users)
    sessions = rng.choice(n_users, size=2 * n_samples, p=user_effect / user_effect.sum())

    def encoder(x):
        uid = hashlib.md5(str(x).encode()).hexdigest()
        return (uid, 'test' if int(uid, 16) % 2 else 'control')

    df = pd.DataFrame(list(map(encoder, sessions)), columns=['user_id', 'group'])
    return df.assign(metric=100 + user_effect[sessions] * rng.lognormal(mean=0, sigma=1, size=2 * n_samples))


df = generate_samples(1000, 10000)
print(f'Rows: {df.shape[0]},  unique users: {df.user_id.nunique()}')
df.sample(3, random_state=1)
```

</details>

    Rows: 20000,  unique users: 1000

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

|       | user_id                          | group   | metric     |
|-------|----------------------------------|---------|------------|
| 11456 | 98f13708210194c475687be6106a3b84 | control | 101.382151 |
| 16528 | 539fd53b59e3bb12d203f45a912eeaf2 | control | 101.209583 |
| 3253  | 934815ad542a4a7c5e8a2dfa04fea9f5 | test    | 102.710108 |

</div>

## Оценка дисперсии: три подхода

Каждый подход оценивает 95% доверительный интервал для **среднего на сессию в контрольной группе**, то есть отношения $\sum X_i / \sum Y_i$.
Поскольку сессии распределяются пропорционально $u_i$, истинное значение равно $100 + e^{1.5 \sigma^2 + 0.5} \approx 101.89$ при $\sigma = 0.3$.
Сравним, насколько широк — и насколько корректен — каждый интервал.

<details class="code-fold">
<summary>A. По строкам (некорректно)</summary>

``` python
row_level = df.groupby('group')['metric'].agg(['mean', 'var'])
report(
    'A. Row-level',
    row_level.loc['control', 'mean'],
    row_level.loc['control', 'var'],
    (df.group == 'control').sum(),
)
```

</details>

    A. Row-level:  mean=101.94,  95% CI = [101.89, 102.0],  width=0.11

Подход по строкам считает каждую сессию контрольной группы независимым наблюдением. Его точечная оценка — ровно отношение сумм, но дисперсия сильно занижена, потому что многие строки принадлежат одному и тому же пользователю.

<details class="code-fold">
<summary>B. Наивное среднее по пользователям (некорректно)</summary>

``` python
temp = (
    df.groupby(['group', 'user_id'])['metric']
    .agg(['sum', 'count'])
    .reset_index(level=1)
)
temp['avg'] = temp['sum'] / temp['count']
user_level = temp.groupby('group')['avg'].agg(['mean', 'var'])

report(
    'B. User avg',
    user_level.loc['control', 'mean'],
    user_level.loc['control', 'var'],
    temp.loc['control'].shape[0],
)
```

</details>

    B. User avg:  mean=101.76,  95% CI = [101.69, 101.82],  width=0.13

Усреднение пользовательских средних не даёт ни правильной точечной оценки (среднее средних $\neq$ отношение сумм), ни правильной дисперсии, потому что знаменатель $Y_i$ у пользователей разный.

<details class="code-fold">
<summary>C. Дельта-метод (корректно)</summary>

``` python
X_control = temp.loc['control', 'sum'].values
Y_control = temp.loc['control', 'count'].values

ctrl = RatioXY(X_control, Y_control)
lo, hi = ctrl.deltaci(bias=False)
print(
    f'C. Delta Method:  mean={ctrl.point_estimate():.2f},  '
    f'95% CI = [{lo:.2f}, {hi:.2f}],  width={hi-lo:.2f}'
)
```

</details>

    C. Delta Method:  mean=101.94,  95% CI = [101.85, 102.03],  width=0.18

Дельта-метод даёт **более широкий** доверительный интервал — не потому, что он менее точен, а потому, что правильно учитывает дополнительную неопределённость из знаменателя. Более узкие интервалы подходов A и B излишне самоуверенны и в A/B-тесте завысили бы долю ложноположительных результатов.

### Как часто интервал накрывает истинное значение?

Одному набору данных может просто повезти, поэтому повторим эксперимент 1 000 раз и посчитаем, как часто каждый 95% доверительный интервал содержит истинное значение.

<details class="code-fold">
<summary>Покрытие на 1 000 симуляциях</summary>

``` python
TRUE_MEAN = 100 + np.exp(1.5 * 0.3**2 + 0.5)


def control_cis(df):
    control = df[df.group == 'control']
    users = control.groupby('user_id')['metric'].agg(['sum', 'count'])
    avg = users['sum'] / users['count']
    return {
        'A. Row-level': control['metric'].mean() + np.array([-1, 1]) * z * np.sqrt(control['metric'].var() / len(control)),
        'B. User avg': avg.mean() + np.array([-1, 1]) * z * np.sqrt(avg.var() / len(avg)),
        'C. Delta Method': RatioXY(users['sum'].values, users['count'].values).deltaci(),
    }


hits = pd.DataFrame([
    {name: lo <= TRUE_MEAN <= hi for name, (lo, hi) in control_cis(generate_samples(1000, 10000, seed=s)).items()}
    for s in range(1000)
])
print(f'True value: {TRUE_MEAN:.2f}')
print('Coverage of the 95% CI:')
print(hits.mean().map('{:.1%}'.format).to_string())
```

</details>

    True value: 101.89
    Coverage of the 95% CI:
    A. Row-level       80.1%
    B. User avg         0.2%
    C. Delta Method    96.4%

Обещание выполняет только дельта-метод: его интервал накрывает истинное значение в 96.4% случаев, близко к номинальным 95%. Интервал по строкам накрывает его лишь в 80.1% случаев, потому что игнорирует корреляцию сессий одного пользователя, а среднее по пользователям — почти никогда: оно оценивает совсем другую величину, среднее из средних по пользователям, где пользователь с одной сессией весит столько же, сколько самый активный.

<details class="code-fold">
<summary>График сравнения доверительных интервалов</summary>

``` python
import plotly.graph_objs as go
from pathlib import Path


def find_git_repo(path=None):
    source = Path(path) if path else Path.cwd()
    for p in source.parents:
        if (p / '.git').is_dir():
            return p


row_mean = row_level.loc['control', 'mean']
row_var = row_level.loc['control', 'var']
n_rows = (df.group == 'control').sum()
row_lo, row_hi = row_mean - z * np.sqrt(row_var / n_rows), row_mean + z * np.sqrt(row_var / n_rows)

usr_mean = user_level.loc['control', 'mean']
usr_var = user_level.loc['control', 'var']
n_users = temp.loc['control'].shape[0]
usr_lo, usr_hi = usr_mean - z * np.sqrt(usr_var / n_users), usr_mean + z * np.sqrt(usr_var / n_users)

dlt_lo, dlt_hi = ctrl.deltaci()
dlt_mean = ctrl.point_estimate()

labels = ['A. Row-Level', 'B. User Average', 'C. Delta Method']
means  = [row_mean, usr_mean, dlt_mean]
lows   = [row_lo,  usr_lo,  dlt_lo]
highs  = [row_hi,  usr_hi,  dlt_hi]

figure = go.Figure()
figure.add_trace(go.Scatter(
    x=labels, y=means,
    error_y=dict(
        type='data', symmetric=False,
        array=[hi - m for m, hi in zip(means, highs)],
        arrayminus=[m - lo for m, lo in zip(means, lows)],
    ),
    mode='markers',
    marker=dict(size=12),
    name='95% CI',
))
figure.add_hline(y=TRUE_MEAN, line=dict(color='gray', dash='dot'), annotation_text='true value')
figure.update_layout(
    title={'text': '95% Confidence Intervals — Three Approaches', 'x': 0.5},
    yaxis_title='Estimated Mean',
    template='plotly_dark',
)
figure.show()
```

</details>
{{< plotly obj=delta-method-ci >}}

## Заключение

Если метрика A/B-теста — отношение (выручка на визит, события на пользователя, средний чек), правильный инструмент для оценки дисперсии — дельта-метод.
Ему нужны всего три агрегата на пользователя ($\sum X_i$, $\sum Y_i$, $\sum X_i Y_i$), он без труда записывается на SQL и готов к продакшену без всякой дополнительной инфраструктуры.

Наивные альтернативы либо занижают дисперсию, либо вообще оценивают другую величину, поэтому их доверительные интервалы промахиваются мимо истинного значения намного чаще обещанных 5%, а тесты слишком часто отвергают нулевую гипотезу.

## Источники

1.  Deng, A. et al. (2018). [Applying the Delta Method in Metric Analytics](https://arxiv.org/pdf/1803.06336.pdf) — оригинальная статья, на которой основана эта реализация.
2.  [Medium: применение дельта-метода для анализа A/B-тестов](https://medium.com/@ahmadnuraziz3/applying-delta-method-for-a-b-tests-analysis-8b1d13411c22)
3.  [StackExchange: пример использования дельта-метода](https://math.stackexchange.com/questions/1598503/example-of-using-delta-method)
4.  [StatLect: дельта-метод — теория с примерами](https://www.statlect.com/asymptotic-theory/delta-method)
5.  Серия Авито о снижении дисперсии — [часть 1](https://habr.com/ru/companies/avito/articles/571094/), [часть 2](https://habr.com/ru/companies/avito/articles/571096/)
