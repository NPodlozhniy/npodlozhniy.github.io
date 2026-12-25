---
title: "«Созревающие» конверсии в A/B-эксперименте"
summary: "Почему нужно уметь ждать и когда когортный подход — это ошибка"
author: "Никита Подложный"
date: "2024-08-20"
format:
    hugo-md:
        output-file: "maturing-conversions.md"
        html-math-method: katex
        code-fold: true
jupyter: python3
execute:
    enabled: false
---

<!-- comment it out
<script src="https://cdnjs.cloudflare.com/ajax/libs/require.js/2.3.6/require.min.js" integrity="sha512-c3Nl8+7g4LMSTdrm621y7kf9v3SDPnhxLNhcjFJbKECVnmZHTdo+IRO05sNLTH/D3vA6u1X32ehoLC7WFVdheg==" crossorigin="anonymous"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/jquery/3.5.1/jquery.min.js" integrity="sha512-bLT0Qm9VnAYZDflyKcBaQ2gg0hSYNQrJ8RilYldYQ1FxQYoCLtUjuuRuZo+fjqhx/qtq/1itJ0C2ejDxltZVFg==" crossorigin="anonymous"></script>
<script type="application/javascript">define('jquery', [],function() {return window.jQuery;})</script>
<script src="https://unpkg.com/@jupyter-widgets/html-manager@*/dist/embed-amd.js" crossorigin="anonymous"></script>
-->


## Предыстория

Привет! С последнего поста прошло какое-то время — тогда я объяснял, почему при многовариантном тестировании обязательно нужна поправка Даннета.
На этот раз хочу поднять тему «созревающих» метрик, в частности конверсий: как правильно анализировать эксперимент с такой целевой метрикой, какие есть варианты и какой из них мы применяем в HomeBuddy, где стараемся выжать максимум из каждого эксперимента.

### Перед началом

Как обычно, код для демонстрации написан на Python, поэтому, чтобы полностью разобраться в материале, лучше иметь хотя бы базовый опыт с языком и его основными пакетами. Впрочем, я добавляю подробные комментарии, так что даже если вы не программируете, суть всё равно уловите.

> *Дисклеймер: исходный ноутбук написан на Python 3.11.4, и для воспроизводимости результатов ниже приведён список используемых пакетов с их версиями.*

<details>
<summary>Код</summary>

``` python
pip install --quiet --upgrade numpy==1.25.2 pandas==2.0.3 scipy==1.11.2 statsmodels==0.14.0 podlozhnyy_module==2.5.3
```

</details>

### Данные

Нам нужно больше данных!
На этот раз симулировать данные чуть сложнее, чем в случае обычной конверсии, потому что нужно задать кривую созревания.

Если вы не знакомы с понятием созревания, приведу пример: представьте, что целевая метрика в A/B-эксперименте — глубокая конверсия из визита в конечную цель. Это может быть заказ в каком-нибудь интернет-магазине или первый платёж в мобильной игре.

Обычно у всех таких глубоких действий есть общее: это события, которые приносят выручку, поэтому они — хороший прокси для оценки успеха эксперимента. С другой стороны, им нужно время, чтобы произойти: в зависимости от специфики бизнеса это могут быть даже дни или недели.

В контексте HomeBuddy это может быть встреча (appointment) или сделка — наша путеводная звезда (north star), ведь это реперная точка, в которой обе стороны (лид и подрядчик) достигают своей главной цели.

Чтобы не раскрывать карты, предлагаю взять произвольную кривую созревания, не связанную с нашими данными, — тем не менее это вполне жизненный пример того, как метрика набирает своё итоговое значение.

Кривые созревания обычно очень хорошо описываются [распределением Парето](https://en.wikipedia.org/wiki/Pareto_distribution). Изначально его придумали для описания распределения богатства в обществе, но теория за ним уходит гораздо дальше широко известного принципа Парето 80-20: по сути это параметрическое распределение, которое хорошо описывает сильно скошенные выборки с длинным тяжёлым хвостом.

Если хотите проверить на прочность свою метрику с помощью материалов из поста, попробуйте функцию [ParetoApprox](https://github.com/NPodlozhniy/podlozhnyy-module/blob/d01847c676180537cc2f0a3279f2ae2748d1fecf/podlozhnyy_module/pareto.py#L7) из моего модуля: она подбирает параметры распределения Парето, которые лучше всего описывают переданный массив данных, — и вуаля, у вас есть случайная величина, описывающая вашу метрику, а значит, можно сэмплировать сколько угодно и проверять гипотезы о применяемых методах.

В этом посте остановимся на одном конкретном и вполне реалистичном распределении созревания метрики по дням.

<details>
<summary>Код</summary>

``` python
import numpy as np
import pandas as pd

import podlozhnyy_module as pm

from tqdm.notebook import tqdm
```

</details>

Важный момент: вряд ли стоит ожидать, что все посетители в итоге достигнут цели. Те, кто достигнет, описываются распределением Парето, но большая часть посетителей не сконвертируется никогда, поэтому истинное распределение посетителей — это смесь никогда не сконвертировавшихся и всех остальных, у которых день конверсии распределён по Парето.

К счастью, я уже сделал такое «расширенное» распределение Парето, и метрику такой природы можно задать прямо из коробки:
[ParetoExtended](https://github.com/NPodlozhniy/podlozhnyy-module/blob/d01847c676180537cc2f0a3279f2ae2748d1fecf/podlozhnyy_module/pareto.py#L54) помимо специфичных для Парето параметров `alpha`, `loc` и `scale` принимает `default_proba` и `default_value`: какая доля посетителей в итоге не сконвертируется никогда и какое конкретное значение им присвоить. Это произвольное (обычно отрицательное) число, которое лежит на оси X левее основного распределения Парето.

<details>
<summary>Код</summary>

``` python
f = pm.pareto.ParetoExtended(
    alpha=1.161,
    default_value=0,
    default_proba=0.5
)
```

</details>

Для примера вот метрика, где итоговая конверсия — половина пользователей (другая половина не конвертируется никогда), а сами конверсии происходят по хрестоматийному принципу Парето 80-20

<details>
<summary>Код</summary>

``` python
from matplotlib import pyplot as plt

plt.style.use('dark_background')


def plot_maturating_curve(f: pm.pareto.ParetoExtended, xmin=0, ymin=None) -> None:
    """
    Plot maturating curve for the conversion that has given distribution
    """

    xarr = np.linspace(xmin, 24, 100)
    cdf = [f.cdf(x) for x in xarr]

    weeks_x = range(6, 24, 7)
    weeks_cdf = [f.cdf(x) for x in weeks_x]

    plt.plot(xarr, cdf, 'y-', linewidth=2)
    plt.scatter(x=weeks_x, y=weeks_cdf, marker='o', s=36, c='y')

    plt.xlabel('Day No.')
    plt.ylabel('Cumulative Share of Conversions')
    plt.title('Maturating Curve')
    plt.xlim([min(xarr), max(xarr) + 1])
    plt.ylim([ymin if ymin else f._zero_p, 1.0])
    plt.grid()
    plt.show()

plot_maturating_curve(f, xmin=1)
```

</details>

![](/posts/maturing-conversions/MaturityResearch_files/figure-markdown_strict/cell-5-output-1.png)

Линия начинается с 0.5, потому что `default_proba` задаёт, что конверсия в итоге будет только у половины пользователей; у другой половины конверсии не будет вовсе, поэтому они «созревают» уже в первый день.

<details>
<summary>Код</summary>

``` python
# eval: false
sample = f.rvs(100_000)

# 80th percentile of Pareto part is 90th percentile of declared random variable
# as half of values are set to zero with default_proba
percentile80 = np.percentile(sample, 90)

print(f"20% of population possess {sum(sample[sample >= percentile80]) / sum(sample):.1%} of wealth")
```

</details>

    20% of population possess 75.2% of wealth

Как видите, всё работает как задумано, и вдобавок есть гибкость при сэмплировании, поскольку несконвертировавшиеся пользователи уже встроены в распределение

## Исследование мощности

Цель статьи — разобраться, что происходит с мощностью эксперимента, если «созревающую» конверсию не учитывать должным образом

### Размер выборки

Для начала зададим несколько вводных параметров и перейдём к расчёту размера выборки, который нужен для мощности 80%. Мы исследуем глубокую конверсию, поэтому базовое значение — порядка десятых долей процента; кроме того, как обычно и бывает, будем использовать многовариантное тестирование.

<details>
<summary>Код</summary>

``` python
from podlozhnyy_module.abtesting import ZDunnett
from statsmodels.stats.proportion import proportion_confint


CONVERSION = 0.004
N_GROUPS = 3
DURATION_DAYS = 21
USERS_PER_DAY = 10_000
EFFECT_SIZE = 0.12


from scipy.stats import norm, binom

def min_sample_size(mde: float, var: float, alpha: float=0.05, power: float=0.8):
    """
    General-purpose calculator for T-test sample size.
    As long as a variance is supplied as a parameter, 
    it can be accounted for different variations of a classical test.

    Args:
        mde: absolute value of a minimal detectable effect
        var: variance of leveraged T-statistic
        alpha: Type I error rate
        power: 1 - Type II error rate
    Returns:
        int, minimum size of each sample
    """
    effect_size = mde / var ** 0.5
    return round(2 * ((norm.ppf(1 - alpha/2) + norm.ppf(power)) / effect_size) ** 2)
```

</details>

Для точного расчёта размера получим нормальную оценку дисперсии из симуляции будущего эксперимента. Число конверсий считаем биномиальной случайной величиной, как будто созревания нет, — это равносильно оценке размера по историческому значению вашей конверсии.

<details>
<summary>Код</summary>

``` python
input = dict()

input["names"] = [chr(ord("A") + i) for i in range(N_GROUPS)]
input["variant"] = input["names"][-1]

input["base"] = [DURATION_DAYS * USERS_PER_DAY] * N_GROUPS
input["target"] = [binom(n=DURATION_DAYS * USERS_PER_DAY, p=CONVERSION).rvs() for _ in range(N_GROUPS)]

test = ZDunnett(input, "base", "target", "names", "variant")

test.groups_results()
```

</details>

    {'variant': ['B', 'C'],
     'statistic': array([-0.71881574, -0.47094824]),
     'p-value': array([0.69330407, 0.85181339])}

<details>
<summary>Код</summary>

``` python
min_sample_size(mde=EFFECT_SIZE * CONVERSION, var=test.variance, alpha=0.1, power=0.8)
```

</details>

    207983

Конечно, у этой оценки дисперсии есть своя дисперсия, но по сути при остальных входных параметрах достаточно провести эксперимент длительностью 21 день по 10K пользователей в день, чтобы получить мощность 80%, — если после окончания набора ждать бесконечно долго и, соответственно, учесть каждую конверсию, которая рано или поздно случится.

### Монте-Карло

Давайте построим процедуру, чтобы посмотреть на мощность при досрочной остановке для разных временных окон. И, как велит хорошая привычка, сначала убедимся в корректности критерия — то есть заодно проверим, что FWER контролируется как надо.

<details>
<summary>Код</summary>

``` python
# it can by any negative number, that works just like a signal of the lack of conversion
DEFAULT = -10
```

</details>

Предлагаю взять произвольное расширенное распределение Парето со следующими характеристиками
- 75% конверсий происходят в течение первой недели
- 90% конверсий происходят в течение 3 недель
- общая доля конверсий равна `CONVERSION`

<details>
<summary>Код</summary>

``` python
def distribution(conv_proba: float) -> pm.pareto.ParetoExtended:
    """
    Returns a possible distribution of a maturating metric

    Args:
        conv_proba: ultimate share of conversions
        equals to: 1 - the share of users who will not convert
    """
    return pm.pareto.ParetoExtended(
        alpha=1.136,
        loc=-4.475,
        scale=2.981,
        default_value=DEFAULT,
        default_proba=1-conv_proba,
    )

f = distribution(1.0)

plot_maturating_curve(f, xmin=0, ymin=0.4)

for idx, val in enumerate([f.cdf(x) for x in range(6, 22, 7)]):

    print(f"{val:.0%} of conversions happen during {1 + idx} week{'s' if idx > 0 else ''}")
```

</details>

![](/posts/maturing-conversions/MaturityResearch_files/figure-markdown_strict/cell-11-output-1.png)

    76% of conversions happen during 1 week
    87% of conversions happen during 2 weeks
    91% of conversions happen during 3 weeks

Ещё нам нужен генератор выборок, который учитывает только конверсии, случившиеся до того, как мы делаем вывод. Метод `generate_sample` будет меняться по ходу ноутбука: первая реализация отражает идею делать вывод сразу после остановки эксперимента.

Как обычно, процесс Монте-Карло приходится кстати, когда нужно провести «мета»-эксперименты.
Чтобы упростить код, процедура Монте-Карло обёрнута в функцию, а все нужные параметры передаются как аргументы.

<details>
<summary>Код</summary>

``` python
def generate_sample(
    conv_proba: float,
    exp_duration: int,
    users_per_day: int,
) -> int:
    """
    Build a sample of bernoulli random variable where
    1 = conversion happened during the time of an experiment
    0 = conversion wouldn't happen at all or only after we stopped and draw a conclusion
    The output is the sum of the sample = total number of conversions

    Args:
        conv_proba: ultimate share of conversions
        exp_duration: experiment duration (days)
        users_per_day: number of users received per day
    Returns:
        int: number of registered conversions
    """

    rv = distribution(conv_proba)
    conversions = 0

    for day in range(exp_duration):

        data = rv.rvs(users_per_day)
        conversions += sum((data > DEFAULT) & (data <= day))

    return conversions


def monte_carlo(
    aa_test: bool = True,
    verbose: bool = True,
    n_iterations: int = 1_000,
    exp_duration: int = DURATION_DAYS,
    users_per_day: int = USERS_PER_DAY,
    p_general: float = CONVERSION,
    n_groups: int = N_GROUPS,
    effect_size: float = EFFECT_SIZE,
    alpha: float = 0.10,
    **kwargs,
) -> tuple:

    input = dict.fromkeys(["base", "target", "names", "variant"])
    input["names"] = [chr(ord("A") + i) for i in range(n_groups)]
    input["variant"] = input["names"][-1]

    dunnett_positives = 0
    z_positives = 0

    for i in range(n_iterations):

        input["base"] = [exp_duration * users_per_day] * n_groups
        input["target"] = [
            generate_sample(
                p_general,
                exp_duration,
                users_per_day,
                **kwargs
            ) for _ in range(n_groups - 1)
        ]
        input["target"] += [
            generate_sample(
                p_general * (1 + effect_size * (1 - aa_test)),
                exp_duration,
                users_per_day,
                **kwargs
            )
        ]

        dunnett_test = ZDunnett(input, "base", "target", "names", "variant")

        dunnett_p_value = dunnett_test.groups_results(alternative="two-sided")["p-value"]

        if aa_test:
            if max(dunnett_p_value <= alpha):
                dunnett_positives += 1
        else:
            if isinstance(dunnett_p_value, np.ndarray) and dunnett_p_value[-1] <= alpha:
                dunnett_positives += 1
            elif isinstance(dunnett_p_value, np.float64) and dunnett_p_value <= alpha:
                dunnett_positives += 1
            
    dl, dr = proportion_confint(count=dunnett_positives, nobs=n_iterations, alpha=0.10, method='wilson')

    if verbose:
        buffer_window = kwargs.get("extra_waiting_days")
        baking_window = kwargs.get("baking_window")
        print (
            f"{'FPR ' if aa_test else f'TPR of {effect_size:.0%} effect size {chr(10)}'}"
            f"for {exp_duration}-day's experiment"
            f"{f'{chr(10)}with {buffer_window} buffer days in the end' if buffer_window else ''}"
            f"{f'{chr(10)}with baking window of {baking_window} days' if baking_window else ''}"
            f"{chr(10)}where {users_per_day:,} users are exposed per day:{chr(10)}"
            f" {dunnett_positives / n_iterations:.3f} ± {(dr - dl) / 2:.3f}"
        )
    return [dl, dunnett_positives / n_iterations, dr]
```

</details>

### Корректность

Перепроверить, что используемый критерий работает как ожидается, никогда не лишне.

<details>
<summary>Код</summary>

``` python
%%time
np.random.seed(2024)
_ = monte_carlo()
```

</details>

    FPR for 21-day's experiment
    where 10,000 users are exposed per day:
     0.101 ± 0.016
    CPU times: total: 8min
    Wall time: 8min 5s

Альфа уверенно лежит внутри границ для вероятности ошибки I рода, так что можно двигаться дальше.

### Мощность

Если не делать паузы после того, как в эксперимент попал последний посетитель, мощность падает до 60% — напомню, что она должна быть 80%, безумие!

<details>
<summary>Код</summary>

``` python
%%time
np.random.seed(2024)
_ = monte_carlo(aa_test=False)
```

</details>

    TPR of 12% effect size 
    for 21-day's experiment
    where 10,000 users are exposed per day:
     0.568 ± 0.026
    CPU times: total: 7min 29s
    Wall time: 7min 32s

Посмотрим, что происходит с мощностью, если не торопиться с выводами.

<details>
<summary>Код</summary>

``` python
def generate_sample(
    conv_proba: float,
    exp_duration: int,
    users_per_day: int,
    extra_waiting_days: int,
) -> int:
    """
    Extra Args:
        extra_waiting_days: how many days we wait until drawing a conclusion
    """

    rv = distribution(conv_proba)
    conversions = 0

    for day in range(exp_duration):

        data = rv.rvs(users_per_day)
        conversions += sum((data > DEFAULT) & (data <= day + extra_waiting_days))

    return conversions
```

</details>

Новый способ генерации выборки даёт дополнительную возможность выбрать, сколько дней мы готовы подождать, прежде чем подводить итоги эксперимента.
Осторожно: код ниже работает долго!

<details>
<summary>Код</summary>

``` python
%%time
np.random.seed(2024)

power_with_waiting = []

for to_wait_for in tqdm(range(1, 22, 2)):
    result = monte_carlo(aa_test=False, verbose=False, extra_waiting_days=to_wait_for)
    power_with_waiting.append(result)
```

</details>
<script type="application/vnd.jupyter.widget-view+json">
{"model_id":"688ad45d75a045a3a805844a0061a3ea","version_major":2,"version_minor":0,"quarto_mimetype":"application/vnd.jupyter.widget-view+json"}
</script>

    CPU times: total: 1h 17min 19s
    Wall time: 1h 17min 40s

<details>
<summary>Код</summary>

``` python
%%time
np.random.seed(2024)

power_with_waiting_4weeks = []

for to_wait_for in tqdm(range(1, 22, 2)):
    result = monte_carlo(aa_test=False, verbose=False, exp_duration=28, effect_size=0.10, extra_waiting_days=to_wait_for)
    power_with_waiting_4weeks.append(result)
```

</details>
<script type="application/vnd.jupyter.widget-view+json">
{"model_id":"ca3184db00364f349af039725caa487d","version_major":2,"version_minor":0,"quarto_mimetype":"application/vnd.jupyter.widget-view+json"}
</script>

    CPU times: total: 1h 37min 48s
    Wall time: 1h 37min 56s

График наглядно показывает, насколько важно не торопиться с выводами, — к слову, в обычной жизни это работает точно так же!
Мы теряем около 10 процентных пунктов мощности, если не готовы подождать ещё неделю.

<details>
<summary>Код</summary>

``` python
import plotly.express as px
import plotly.graph_objs as go

def hex2rgba(hex, alpha):
    """
    Convert plotly hex colors to rgb and enables transparency adjustment
    """
    col_hex = hex.lstrip('#')
    col_rgb = tuple(int(col_hex[i : i + 2], 16) for i in (0, 2, 4))
    col_rgb += (alpha,)
    return 'rgba' + str(col_rgb)

def get_new_color(colors):
    while True:
        for color in colors:
            yield color

colors_list = px.colors.qualitative.Plotly
rgba_colors = [hex2rgba(color, alpha=0.5) for color in colors_list]
palette = get_new_color(rgba_colors)

def add_chart(figure, data, title=None, showtitle=False):

    x = list(range(1, 22, 2))
    color = next(palette)
    
    figure.add_trace(
        go.Scatter(
            name=title if title else "Point Estimate",
            x=x,
            y=[v[1] for v in data],
            mode='lines',
            line=dict(color=color),
            showlegend=showtitle,
        ),
    )
    figure.add_trace(
        go.Scatter(
            name='Upper Bound',
            x=x,
            y=[v[2] for v in data],
            mode='lines',
            line=dict(width=0),
            marker=dict(color="#444"),
            hovertemplate="%{y:.3f}",
            showlegend=False,
        ),
    )
    figure.add_trace(
        go.Scatter(
            name='Lower Bound',
            x=x,
            y=[v[0] for v in data],
            mode='lines',
            line=dict(width=0),
            marker=dict(color="#444"),            
            hovertemplate="%{y:.3f}",
            showlegend=False,
            fillcolor=color,
            fill='tonexty',
        ),
    )


figure = go.Figure()

add_chart(figure, power_with_waiting)

figure.update_xaxes(
    title_text="Days passed since the exposure was stopped until a conclusion was made"
)

figure.update_layout(
    yaxis_title='True Positive Rate',
    title={
        "x": 0.5,
        "text": 'Power of criterion',
    },
    hovermode="x",
    template="plotly_dark",
)

figure.show()
```

</details>

{{< plotly obj=power-dynamic-with-waiting >}}

По сути, это упрощённый пример: в реальных экспериментах обычно больше скрытых переменных, которые влияют на созревание метрик, — рабочие дни и часы, праздники и т.д.
Чтобы показать зависимость от дня недели, добавлю простую недельную сезонность.
Проще говоря, добавляется задержка созревания метрики на выходных: так имитируется бизнес-процесс, который нельзя выполнить в выходные, поэтому конверсии случаются только в рабочие дни.
Конечно, пример сильно упрощён: он учитывает только первую неделю созревания и не учитывает разброс числа пользователей по дням, но результат говорит сам за себя.

<details>
<summary>Код</summary>

``` python
def generate_sample(
    conv_proba: float,
    exp_duration: int,
    users_per_day: int,
    extra_waiting_days: int,
    weekday_exp_start: int,
) -> int:
    """
    Extra Args:
        weekday_exp_start: number of a weekday in ISO format
        From 1 through 7, where Monday = 1 and so on
    """

    rv = distribution(conv_proba)
    conversions = 0

    for day in range(exp_duration):
        data = rv.rvs(users_per_day)
        if weekday_exp_start and (weekday_exp_start + day) % 6 == 0:
            conversions += sum((data > DEFAULT) & (data + 2 <= day + extra_waiting_days))
        elif weekday_exp_start and (weekday_exp_start + day) % 7 == 0:
            conversions += sum((data > DEFAULT) & (data + 1 <= day + extra_waiting_days))
        else:
            conversions += sum((data > DEFAULT) & (data <= day + extra_waiting_days))

    return conversions
```

</details>

Как правило, эксперименты запускают и анализируют только в рабочие дни: если эксперимент запустили в ночь с понедельника на вторник, то остановят его в такую же ночь через несколько недель, а проанализируют на следующий день.
Предлагаю воспроизвести эту схему и считать, что вывод мы делаем на следующий день после остановки (для простоты можно представить, что все эксперименты запускаются в полночь).
Как мощность эксперимента зависит от дня недели, в который его запустили?

<details>
<summary>Код</summary>

``` python
%%time
np.random.seed(2024)

weekday_power = []

for day_of_week in tqdm(range(1, 6)):
    result = monte_carlo(aa_test=False, verbose=False, extra_waiting_days=0, weekday_exp_start=day_of_week)
    weekday_power.append(result)
```

</details>
<script type="application/vnd.jupyter.widget-view+json">
{"model_id":"cddeaf2b36f248c1b0de1734f70ed54d","version_major":2,"version_minor":0,"quarto_mimetype":"application/vnd.jupyter.widget-view+json"}
</script>

    CPU times: total: 33min 27s
    Wall time: 33min 28s

<details>
<summary>Код</summary>

``` python
import plotly.graph_objects as go

fig = go.Figure()

fig.add_trace(go.Bar(
    name='TPR',
    x=['Mon', 'Tue', 'Wed', 'Thu', 'Fri'],
    y=[v[1] for v in weekday_power],
    marker_color=next(palette),
    error_y=dict(type='data', array=[round(v[1] - v[0], 3) for v in weekday_power]),
))

fig.update_layout(
    yaxis_title='True Positive Rate',
    title={
        "x": 0.5,
        "text": 'Power of criterion',
    },
    hovermode="x",
    template="plotly_dark",
)

fig.show()
```

</details>

{{< plotly obj=power-by-weekdays >}}

Как и ожидалось, худший день недели — понедельник. Интересно, что будет с мощностью, если мы готовы отложить анализ ещё на неделю, до следующего понедельника?

<details>
<summary>Код</summary>

``` python
np.random.seed(2024)
_ = monte_carlo(aa_test=False, extra_waiting_days=7, weekday_exp_start=1)
```

</details>

    TPR of 12% effect size 
    for 21-day's experiment
    with 7 buffer days in the end
    where 10,000 users are exposed per day:
     0.623 ± 0.025

Это повышает мощность и сглаживает эффект дня недели. Вот что я предлагаю вынести отсюда: любая дополнительная зависимость усложняет процесс и может снизить мощность, но подождать лишнюю неделю, чтобы метрика успела созреть, в любом случае выглядит решением.

### Окно созревания

Часто предлагают использовать окно созревания (baking window): для каждой когорты засчитывать конверсию только в пределах заданного временного окна. Это рабочий вариант и вообще популярная техника.
Давайте сравним мощность такого «когортного» подхода с базовым «считаем всё, что сконвертировалось к текущему моменту».

<details>
<summary>Код</summary>

``` python
def generate_sample(
    conv_proba: float,
    exp_duration: int,
    users_per_day: int,
    baking_window: int,
) -> int:
    """
    Extra Args:
        baking_window: only count a conversion if it happens during this number of days
    """

    rv = distribution(conv_proba)
    data = rv.rvs(users_per_day * exp_duration)
    conversions = sum((data > DEFAULT) & (data < baking_window))

    return conversions
```

</details>

Размер выборки нужно пересчитать, потому что теперь он будет другим: итоговая конверсия ниже, ведь для каждой когорты мы учитываем только определённое временное окно.

<details>
<summary>Код</summary>

``` python
input = dict()

input["names"] = [chr(ord("A") + i) for i in range(N_GROUPS)]
input["variant"] = input["names"][-1]

input["base"] = [DURATION_DAYS * USERS_PER_DAY] * N_GROUPS
input["target"] = [generate_sample(CONVERSION, DURATION_DAYS, USERS_PER_DAY, baking_window=7) for _ in range(N_GROUPS)]

test = ZDunnett(input, "base", "target", "names", "variant")

test.groups_results()
```

</details>

    {'variant': ['B', 'C'],
     'statistic': array([0.77838058, 0.30579237]),
     'p-value': array([0.65239556, 0.93402278])}

<details>
<summary>Код</summary>

``` python
min_sample_size(mde=EFFECT_SIZE * np.mean(test.p_samples / test.n_samples), var=test.variance)
```

</details>

    344708

Как видите, для этой техники нужно больше дней набора, а затем ещё и дни после окончания эксперимента, пока мы ждём, когда конверсия сойдётся.

<details>
<summary>Код</summary>

``` python
np.random.seed(2024)
_ = monte_carlo(aa_test=False, baking_window=7)
```

</details>

    TPR of 12% effect size 
    for 21-day's experiment
    with baking window of 7 days
    where 10,000 users are exposed per day:
     0.594 ± 0.026

Если дополнительных дней не давать, мощность довольно низкая, но для более длинного эксперимента она гораздо выше.

<details>
<summary>Код</summary>

``` python
np.random.seed(2024)
_ = monte_carlo(aa_test=False, exp_duration=28, baking_window=7)
```

</details>

    TPR of 12% effect size 
    for 28-day's experiment
    with baking window of 7 days
    where 10,000 users are exposed per day:
     0.712 ± 0.024

Интересно, какая из стратегий окажется лучше, поэтому сравним их на разных временных интервалах.
- первая — это просто то, сколько дней мы ждём после окончания эксперимента перед анализом
- во второй дополнительно применяется окно созревания: конверсию засчитываем, только если она попала в окно, ширина которого в точности равна паузе после окончания эксперимента

<details>
<summary>Код</summary>

``` python
%%time
np.random.seed(2024)

power_baking_window = []

for to_wait_for in tqdm(range(1, 22, 2)):
    result = monte_carlo(aa_test=False, verbose=False, baking_window=to_wait_for)
    power_baking_window.append(result)
```

</details>
<script type="application/vnd.jupyter.widget-view+json">
{"model_id":"efa549a869964e18866bdbc89d8e6f8c","version_major":2,"version_minor":0,"quarto_mimetype":"application/vnd.jupyter.widget-view+json"}
</script>

    CPU times: total: 1h 16min 21s
    Wall time: 1h 16min 40s

<details>
<summary>Код</summary>

``` python
figure = go.Figure()

add_chart(figure, power_with_waiting, title="w/o baking window", showtitle=True)
add_chart(figure, power_baking_window, title="with baking window", showtitle=True)

figure.update_xaxes(
    title_text="Days passed since the exposure was stopped (doubles up as baking window width)"
)

figure.update_layout(
    yaxis_title='True Positive Rate',
    title={
        "x": 0.5,
        "text": 'Power of criterion (3 weeks experiment)',
    },
    hovermode="x",
    template="plotly_dark",
)

figure.show()
```

</details>

{{< plotly obj=power-comparison-baking-window >}}

Итак, для разобранной схемы очевидно, что базовый подход выигрывает и по мощности равномерно не хуже.
Он даёт заметно более высокую мощность, если подождать всего несколько дней после эксперимента, а если у вас хватает терпения ждать дольше, разница несущественна.

<details>
<summary>Код</summary>

``` python
%%time
np.random.seed(2024)

power_baking_window_4weeks = []

for to_wait_for in tqdm(range(1, 22, 2)):
    result = monte_carlo(aa_test=False, verbose=False, exp_duration=28, effect_size=0.10, baking_window=to_wait_for)
    power_baking_window_4weeks.append(result)
```

</details>
<script type="application/vnd.jupyter.widget-view+json">
{"model_id":"8a07f745d3634dd0861ae668aa44c61d","version_major":2,"version_minor":0,"quarto_mimetype":"application/vnd.jupyter.widget-view+json"}
</script>

    CPU times: total: 1h 43min 17s
    Wall time: 1h 43min 22s

И последнее, что важно упомянуть, — как на эту тенденцию влияет длительность эксперимента.
Довольно очевидно, что чем дольше идёт эксперимент, тем слабее эффект ожидания (при той же кривой созревания целевой метрики).
Вот сравнение, аналогичное предыдущему, но для 4-недельного эксперимента с чуть меньшим размером эффекта, чтобы значения мощности получились близкими.

<details>
<summary>Код</summary>

``` python
figure = go.Figure()

add_chart(figure, power_with_waiting_4weeks, title="w/o baking window", showtitle=True)
add_chart(figure, power_baking_window_4weeks, title="with baking window", showtitle=True)

figure.update_xaxes(
    title_text="Days passed since the exposure was stopped (doubles up as baking window width)"
)

figure.update_layout(
    yaxis_title='True Positive Rate',
    title={
        "x": 0.5,
        "text": 'Power of Сriterion (4 weeks experiment)',
    },
    hovermode="x",
    template="plotly_dark",
)

figure.show()
```

</details>

{{< plotly obj=power-comparison-baking-window-4weeks >}}

Итак, два наблюдения:
- похоже, что, какой бы ни была длительность эксперимента, стратегия, где учитываются все события, работает лучше при коротком окне созревания
- ждать хотя бы неделю после окончания эксперимента, чтобы успели случиться новые конверсии, обязательно только для коротких экспериментов

## Заключение

Теперь вы знаете, как важно дать метрике время созреть и не спешить с выводами по «серым» экспериментам: если сразу после остановки эксперимента вы не получили статистически значимого результата, это ещё не значит, что вы не получите его чуть позже.

Эффект особенно силён для коротких экспериментов. На ваших данных временные рамки могут сильно отличаться, но правило остаётся неизменным: чем дольше идёт эксперимент, тем меньше мощности вы теряете, делая вывод сразу после его окончания. Тем не менее определённо имеет смысл дать недавним пользователям время сконвертироваться, если вы хотите учитывать их наравне с теми, кто пришёл раньше, — иначе поведение последних пользователей игнорируется, и вывод опирается в основном на тех, кто пришёл раньше.

И последняя мысль: хорошо известные техники подходят под вашу конкретную схему далеко не всегда. В нашем случае было легко показать, что переход на окно созревания может только снизить мощность или увеличить длительность эксперимента (а то и всё сразу), так что более простой подход по умолчанию работает равномерно лучше.
