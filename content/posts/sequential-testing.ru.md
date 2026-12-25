---
title: "Руководство по последовательному тестированию"
summary: "Как GST часто понимают неправильно и почему его настоящая версия намного лучше AVI?"
author: "Никита Подложный"
date: "2024-12-25"
format:
    hugo-md:
        output-file: "sequential-testing.md"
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
-->


# Введение

Последовательное тестирование заметно набрало популярность в A/B-тестах: оно позволяет сократить нужный размер выборки и длительность эксперимента, сохраняя статистическую корректность. Такой подход допускает промежуточные анализы по мере накопления данных и даёт возможность остановить эксперимент досрочно, если появился явный победитель или стало очевидно, что эффект слишком мал, чтобы продолжать тест (остановка по бесперспективности, futility)

В этой статье мы отойдём от теоретических тонкостей задачи и вместо этого подробно разберём доступные решения для последовательного тестирования. Обсудим их реализации, сравним качество и выделим сильные и слабые стороны. Разобрав эти практические аспекты, я хочу дать практикам всё необходимое, чтобы осознанно встраивать последовательное тестирование в свой процесс A/B-тестирования.

# Подход

Среди множества дизайнов последовательного тестирования выделяются, по сути, два больших семейства алгоритмов: групповой последовательный тест (Group Sequential Testing, GST) и Always Valid Inference (AVI). За ними стоят разные философии того, как проводить промежуточные анализы и по каким критериям останавливать эксперимент.

-   GST работает с заранее заданными точками промежуточного анализа и на каждом этапе решает, останавливать ли эксперимент, по заранее определённым границам остановки.

-   AVI допускает непрерывный мониторинг и даёт корректные доверительные интервалы в любой момент, поэтому подходит, когда длительность эксперимента или частота анализов заранее не известны.

Статья посвящена в первую очередь этим двум техникам: их методологии и тому, что из неё следует на практике.

# Групповое последовательное тестирование

Для группового последовательного тестирования есть удобный [пакет на R](https://github.com/cran/ldbounds/blob/master/R/ldBounds.R), и ниже я покажу, как им пользоваться. А вот для тех, кто по какой-то причине предпочитает Python — нет интерпретатора R, мешают ограничения инфраструктуры или просто так удобнее, — прямой и популярной альтернативы нет. Поэтому мне пришлось написать её самому, и теперь, после тщательного тестирования и бенчмарков, я готов ею поделиться.

## GST на R

Если вы готовы использовать библиотеку на R, есть два варианта: запускать R напрямую или через Python-пакет `rpy2`.
Оба варианта доступны, например, в Google Colab.

Вот пример использования пакета `rpy2` в ноутбуке Colab: R-код запускается из интерпретатора Python с помощью расширения.

### Ноутбук iPython

``` python
%load_ext rpy2.ipython
```

``` python
%%R
R.version.string
install.packages("ldbounds")
```

``` python
%%R
library(ldbounds)
ldBounds(t=seq(1/4, 1, 1/4), iuse=3, phi=1, alpha=0.05, sides=1)$upper.bounds
```

	[1] 2.241403 2.125078 2.018644 1.925452

### Python-файл

Код выше можно переписать в простой `.py`-файл, как показано ниже, и дальше пользоваться созданным пакетом `stats` как обычным Python-пакетом.

> **⚠️ Осторожно**
>
> Например, в Google Colab это не сработает: помимо Python нужен установленный R.

<details>
<summary>Код</summary>

``` python
import rpy2.robjects.packages as rpackages
from rpy2.robjects.vectors import StrVector

utils = rpackages.importr('utils')

# select a mirror for R packages
utils.chooseCRANmirror(ind=1)

# R package names
packnames = ('ldbounds')

# Selectively install what needs to be install.
names_to_install = [
    package for package in packnames if not rpackages.isinstalled(package)
]

if len(names_to_install) > 0:
    utils.install_packages(StrVector(names_to_install))

stats = rpackages.importr('ldbounds')
```

</details>

Если R вам не по душе или его просто нельзя запустить в продовой инфраструктуре (кстати, это самое частое ограничение), дальше начинается именно то, что вам нужно.

## GST на Python

Есть довольно популярная, но неточная реализация от Zalando — [`expan`](https://github.com/zalando/expan/blob/master/expan/core/early_stopping.py).
Она обходится без интегрирования вероятностей и ошибочно использует функцию расходования альфы (alpha spending function) как критическое значение на каждом шаге. Это распространённое заблуждение о подходе с функцией расходования альфы: точно так же устроен целый ряд реализаций, и даже «ведущее мировое издание о data science», как оно само себя называет, иногда допускает ту же ошибку. Например, [Understanding of Group Sequential Testing в Towards Data Science](https://towardsdatascience.com/understanding-group-sequential-testing-befb35cec07a) — хороший пост для новичков, но функция расходования альфы применяется там неверно.
Как будет показано ниже, такой подход статистически некорректен, и его настоятельно рекомендуется избегать.

Вместо этого предлагаю воспользоваться новой библиотекой [`seqabpy`](https://github.com/NPodlozhniy/seqabpy): она мощная и точная и, что важнее, реализована строго по оригинальным статьям — [Interim analysis:
The alpha spending function approach, K. K. Gordon Lan и David L. DeMets (1983)](https://eclass.uoa.gr/modules/document/file.php/MATH301/PracticalSession3/LanDeMets.pdf) и последующим публикациям; все они перечислены в разделе Reference в docstring'ах методов. Давайте посмотрим, что она умеет

<details>
<summary>Код</summary>

``` python
import numpy as np
import pandas as pd

from scipy.stats import norm
```

</details>

`seabpy` выносит групповое последовательное тестирование в отдельный модуль — `gatsby`, название которого — анаграмма **G**roup **S**equential **AB T**esting in **PY**thon, а ниже станет понятно, почему `gatsby` часто называют «Великим Гэтсби»

``` python
#!pip install seqabpy
from seqabpy import gatsby
```

### Lan-DeMets

Функция `calculate_sequential_bounds` реализует строгий подход к расчёту границ в одностороннем GST.
Если передан `beta`, то помимо верхних границ она рассчитывает и нижние: это даёт возможность остановить тест по бесперспективности, сохраняя заданный уровень ошибки II рода. Алгоритм взят из статьи [Group sequential designs using both type I and type II error probability spending functions, Chang MN, Hwang I, Shih WJ. (1998)](https://www.tandfonline.com/doi/abs/10.1080/03610929808832161)

``` python
gatsby.calculate_sequential_bounds(np.linspace(1/10, 1, 10), alpha=0.05, beta=0.2)
```

    Sequential bounds algorithm to stop for futility converged to 0.00064 tolerance in 8 iterations using O'Brien-Fleming spending function.

    (array([-3.02102866, -1.41478896, -0.59632535, -0.05664366,  0.35069266,
             0.68203514,  0.96419224,  1.21185008,  1.43395402,  1.79496377]),
     array([6.08789285, 4.22919942, 3.39632756, 2.90614903, 2.57897214,
            2.34174062, 2.15981329, 2.0146325 , 1.89528829, 1.79496377]))

Функция `ldBounds` возвращает ровно те же числа, что и пакет на R, и повторяет его интерфейс — как на входе, так и на выходе.

Приятный бонус — она поддерживает больше функций расходования, подробности в docstring.

``` python
gatsby.ldBounds(t=np.linspace(1/4, 1, 4), iuse=3, phi=1)
```

    {'time.points': array([0.25, 0.5 , 0.75, 1.  ]),
     'alpha.spending': array([0.0125, 0.0125, 0.0125, 0.0125]),
     'overall.alpha': 0.05,
     'upper.bounds': array([2.24140273, 2.1251188 , 2.01870509, 1.92553052]),
     'nominal.alpha': array([0.0125    , 0.01678835, 0.02175894, 0.02708151])}

Если считать только верхние границы, алгоритм работает быстрее. Учитывая, что границы нужно определить и зафиксировать офлайн ещё до старта эксперимента, такая скорость вполне приемлема; когда дополнительно считаются нижние границы, они же границы бесперспективности, это занимает больше времени

``` python
%%time
gatsby.ldBounds(t=np.linspace(1/10, 1, 10), alpha=0.1)
```

    CPU times: total: 7.73 s
    Wall time: 7.75 s

    {'time.points': array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1. ]),
     'alpha.spending': array([1.97703624e-07, 2.34868089e-04, 2.43757240e-03, 6.62960181e-03,
            1.07070137e-02, 1.37029812e-02, 1.55891351e-02, 1.66134835e-02,
            1.70337597e-02, 1.70513868e-02]),
     'overall.alpha': 0.10000000000000009,
     'upper.bounds': array([5.07115563, 3.4973068 , 2.79510152, 2.38848818, 2.11870064,
            1.92350461, 1.77394818, 1.65463799, 1.55659472, 1.47418673]),
     'nominal.alpha': array([1.97703624e-07, 2.34990500e-04, 2.59417098e-03, 8.45892623e-03,
            1.70578873e-02, 2.72083541e-02, 3.80358613e-02, 4.89989759e-02,
            5.97833696e-02, 7.02156613e-02])}

Пример использования менее популярной функции расходования Haybittle-Peto

``` python
gatsby.ldBounds(t=np.linspace(1/4, 1, 4), iuse=5)
```

    {'time.points': array([0.25, 0.5 , 0.75, 1.  ]),
     'alpha.spending': array([0.0013499, 0.       , 0.       , 0.0486501]),
     'overall.alpha': 0.05,
     'upper.bounds': array([3.        , 3.        , 3.        , 1.63391418]),
     'nominal.alpha': array([0.0013499 , 0.0013499 , 0.0013499 , 0.05113844])}

### GST

`GST` — общая функция, которая учитывает разные отклонения от дизайна эксперимента: иначе говоря, если стратегия подглядывания (peeking) отличается от запланированной, метод корректирует границы так, чтобы по возможности сохранить статистическую корректность.

В частности, она отлично справляется со сдвигом нескольких точек подглядывания, когда их общее число не меняется, и наилучшим возможным образом работает с недобором и перебором выборки (under- и oversampling), хотя в последнем случае процедура не вполне корректна, как мы увидим в разделе с симуляциями.

Идея реализации взята из книги [Group Sequential and Confirmatory Adaptive Designs in Clinical Trials, G. Wassmer и W. Brannath (2016)](https://link.springer.com/book/10.1007/978-3-319-32562-0)

Несколько примеров того, как разные стратегии подглядывания влияют на границы:

``` python
gatsby.ldBounds(t=np.array([0.3, 0.6, 1.0]), alpha=0.025)
```

    {'time.points': array([0.3, 0.6, 1. ]),
     'alpha.spending': array([4.27257874e-05, 3.76533752e-03, 2.11919367e-02]),
     'overall.alpha': 0.02499999999999991,
     'upper.bounds': array([3.92857254, 2.669972  , 1.98103004]),
     'nominal.alpha': array([4.27257874e-05, 3.79287858e-03, 2.37939526e-02])}

-   при недоборе последняя верхняя граница ниже: в этой точке тратится весь оставшийся объём альфы
-   при переборе последняя верхняя граница выше, что помогает контролировать уровень ошибки I рода после того, как ожидаемый размер выборки достигнут

``` python
gatsby.GST(actual=np.array([0.3, 0.6, 0.8]), expected=np.array([0.3, 0.6, 1]), alpha=0.025)
```

    array([3.92857254, 2.669972  , 1.96890411])

``` python
gatsby.GST(actual=np.array([0.3, 0.6, 1.2]), expected=np.array([0.3, 0.6, 1]), alpha=0.025)
```

    array([3.92857254, 2.669972  , 1.98949242])

Недобор и перебор могут возникать и более естественным образом — когда добавляется или убирается несколько точек подглядывания

``` python
gatsby.ldBounds(t=np.array([0.3, 0.6, 0.8, 1.0]), alpha=0.025)
```

    {'time.points': array([0.3, 0.6, 0.8, 1. ]),
     'alpha.spending': array([4.27257874e-05, 3.76533752e-03, 8.40372704e-03, 1.27882097e-02]),
     'overall.alpha': 0.02499999999999991,
     'upper.bounds': array([3.92857254, 2.669972  , 2.28886308, 2.03074404]),
     'nominal.alpha': array([4.27257874e-05, 3.79287858e-03, 1.10436544e-02, 2.11404831e-02])}

``` python
gatsby.GST(actual=np.array([0.3, 0.6, 0.8]), expected=np.array([0.3, 0.6, 0.8, 1]), alpha=0.025)
```

    array([3.92857254, 2.669972  , 2.15083427])

``` python
gatsby.GST(actual=np.array([0.3, 0.6, 1, 1.2]), expected=np.array([0.3, 0.6, 1]), alpha=0.025)
```

    array([3.92857254, 2.669972  , 1.98102292, 2.0375539 ])

`GST` также принимает на вход `int`: если точки подглядывания распределены равномерно, для удобства стоит передавать именно его

``` python
gatsby.GST(7, 7)
```

    array([5.05481268, 3.48557771, 2.78550934, 2.38021304, 2.1113425 ,
           1.9168349 , 1.76778516])

Хотя метод выручает в большинстве сценариев, он поддерживает не все возможные отклонения: начало ожидаемой и фактической стратегий подглядывания должно совпадать. То есть это либо перебор, либо недобор, либо смена точек подглядывания при сохранении их числа

Само собой, применение `GST` и остальных функций выше не ограничено односторонними гипотезами. Чтобы проверить двустороннюю альтернативу, просто возьмите $\alpha$ вдвое меньше, например `0.025`, если хотите проверить двустороннюю гипотезу с уровнем доверия `0.95`, а нижние границы задайте симметрично относительно нуля: по модулю они будут такими же, но со знаком минус.

``` python
gatsby.GST(actual=np.array([0.3, 0.6, 0.9, 1.2]), expected=np.array([0.3, 0.6, 0.8, 1]), alpha=0.025)

# the following will not work
# gatsby.GST(actual=np.array([0.3, 0.6]), expected=np.array([0.8, 1]))
# gatsby.GST(
#     actual=np.array([0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1]),
#     expected=np.array([0.3, 0.6, 0.8, 1])
# )
```

    array([3.92857254, 2.669972  , 2.30467653, 2.05129976])

# Always Valid Inference

Хотя AVI становится всё популярнее в индустрии и обходит GST, стоит отметить, что сейчас нет широко используемых полноценных пакетов на Python или R, посвящённых именно этому подходу.

Есть свежий пакет `savvi`, появившийся в этом году, но он всё ещё в версии `v0..` и пока не получил полноценного признания сообщества. К тому же он опирается только на публикации Lindon et al. [2022](https://openreview.net/pdf?id=a4zg0jiuVi) и [2024](https://arxiv.org/pdf/2210.08589) годов, а ведь есть и другие заметные авторы — например, [Zhao et al.](https://arxiv.org/pdf/1905.10493) и [Howard et al.](https://arxiv.org/abs/1810.08240), чьи подходы мы тоже проверим вместе с работой Линдона

``` python
from seqabpy import gavi
```

В `seqabpy` Always Valid Inference живёт в модуле `gavi`, где пока что основной класс — `AlwaysValidInference`: он реализует доверительные интервалы, корректные в любой момент.
Интервалов, а точнее их непрерывного сравнения с текущим z-score, вполне достаточно для практических решений, но позже появятся и `p-values`, чтобы картина анализа эксперимента была полной.

`AlwaysValidInference` принимает массив размеров выборки, на которых происходит подглядывание, а также дисперсию метрики и точечную оценку разницы.
Методы класса соответствуют разным алгоритмам (подробное описание — в docstring каждого) и возвращают булев массив: отвергается ли для каждого размера нулевая гипотеза в пользу одно- или двусторонней альтернативы.

``` python
avi = gavi.AlwaysValidInference(size=np.arange(10, 100, 10), sigma2=1, estimate=1)
```

`GAVI` — метод, предложенный Howard et al.; в индустрии его широко применяет Eppo

``` python
avi.GAVI(50)
```

    array([False,  True,  True,  True,  True,  True,  True,  True,  True])

`mSPRT` — подход, который M. Lindon предложил в своей статье; его использует Netflix

``` python
avi.mSPRT(0.08)
```

    array([False, False,  True,  True,  True,  True,  True,  True,  True])

`StatSig_SPRT` — вариация, предложенная Zhao et al.; как следует из названия, сейчас её использует StatSig

``` python
avi.StatSig_SPRT()
```

    array([False,  True,  True,  True,  True,  True,  True,  True,  True])

И последний, на этот раз действительно самый критикуемый подход — `statsig_alpha_corrected_v1`, первая попытка StatSig добавить на свою платформу последовательное тестирование. Он здесь в основном для справки — чтобы показать, как последовательное тестирование работать не должно

``` python
avi.statsig_alpha_corrected_v1(100)
```

    array([False, False, False,  True,  True,  True,  True,  True,  True])

# Симуляции

Для тех, кто уже бывал в моём блоге, в способе проверки ничего нового: это старый добрый Монте-Карло. Подробнее — в моих прошлых постах, например [Поправка Даннета для ABC-тестов](https://npodlozhniy.github.io/ru/posts/dunnett-correction/#canonical-ab-test)

Мы измерим долю ложно- и истинноположительных результатов для двух видов целевой метрики: непрерывной величины и конверсии. Кроме того, выясним, насколько разные методы устойчивы к недобору и перебору выборки.

<details>
<summary>Код</summary>

``` python
# Global simulation settings
N = 500
alpha = 0.05
n_iterations = 100_000


def stops_at(is_significant: np.ndarray, sample_size: np.ndarray) -> int:
    """
    Determines the stopping sample size.

    This function identifies the first instance where the input
    condition is True and returns the corresponding sample size.

    Args:
        is_significant: A boolean array of the stop condition for each size
        sample_size: An array of sample sizes.

    Returns:
        The stopping sample size.

    Example:
        >>> detN([False, False, True, True], [50, 100, 150, 200])
        150
    """
    if len(is_significant) != len(sample_size):
        raise ValueError("Input arrays must have the same length.")
    w = np.where(is_significant)[0]
    return None if len(w) == 0 else sample_size[w[0]]
```

</details>

Одна из сильных сторон GST — невероятная свобода в выборе функции расходования: можно экспериментировать и подобрать ту, что лучше всего подходит вашим данным.
Для демонстрации предлагаю взять функцию расходования Kim-DeMets с разными значениями степени $\phi$: чем больше $\phi$, тем строже функция в начале эксперимента.

<details>
<summary>Код</summary>

``` python
gst_linear = gatsby.GST(actual=10, expected=10, iuse=3, phi=1, alpha=alpha)
gst_quadratic = gatsby.GST(actual=10, expected=10, iuse=3, phi=2, alpha=alpha)
gst_cubic = gatsby.GST(actual=10, expected=10, iuse=3, phi=3, alpha=alpha)
```

</details>

Здесь можно поиграть с компромиссом: потратить больше $\alpha$ в начале, чтобы быстрее ловить крупные приросты в тестовой группе, или приберечь основную часть альфы до конца и сохранить максимальную мощность для отвержения гипотезы, когда будет достигнут ожидаемый размер выборки.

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

def add_chart(figure, data, title=None):

    x = np.arange(1, len(data) + 1) / len(data)
    color = next(palette)

    figure.add_trace(
        go.Scatter(
            name=title,
            x=x,
            y=data,
            mode='lines',
            line=dict(color=color, width=4, dash='solid'),
            hovertemplate="%{y:.3f}"
        ),
    )


figure = go.Figure()

add_chart(figure, gst_linear, r"$\text{Linear: } \phi = 1$")
add_chart(figure, gst_quadratic, r"$\text{Quadratic: } \phi = 2$")
add_chart(figure, gst_cubic, r"$\text{Cubic: } \phi = 3$")

figure.update_xaxes(
    title_text="Peeking moments"
)

figure.update_layout(
    yaxis_title="Critical value for z-score",
    title={
        "x": 0.5,
        "text": r"$\text{Kim-DeMets spending function: } \alpha \cdot t^{\phi} \text{ differences}$",
    },
    hovermode="x",
    template="plotly_dark",
)

figure.write_json("alpha-spending-functions-comparison.json")
figure.show()
```

</details>

{{< plotly obj=alpha-spending-functions-comparison >}}

## Изъян expan

Тезис громкий: помните, я обещал доказать, что `expan` неточно определяет границы? Вот быстрое доказательство, код взят без изменений из их GitHub: [zalando/expan/early_stopping](https://github.com/zalando/expan/blob/master/expan/core/early_stopping.py)

<details>
<summary>Код</summary>

``` python
from statsmodels.stats.proportion import proportion_confint


def sample_size(x):
    """ Calculates valid sample size given the data.

    :param x: sample to calculate the sample size
    :type  x: pd.Series or list (array-like)

    :return: sample size of the sample excluding nans
    :rtype: int
    """
    # cast into a dummy numpy array to infer the dtype
    x_as_array = np.array(x)

    if np.issubdtype(x_as_array.dtype, np.number):
        _x = np.array(x, dtype=float)
        x_nan = np.isnan(_x).sum()
    # assuming categorical sample
    elif isinstance(x, pd.core.series.Series):
        x_nan = x.str.contains('NA').sum()
    else:
        x_nan = list(x).count('NA')

    return int(len(x) - x_nan)

def obrien_fleming(information_fraction, alpha=0.05):
    """ Calculate an approximation of the O'Brien-Fleming alpha spending function.

    :param information_fraction: share of the information  amount at the point of evaluation,
                                 e.g. the share of the maximum sample size
    :type  information_fraction: float
    :param alpha: type-I error rate
    :type  alpha: float

    :return: redistributed alpha value at the time point with the given information fraction
    :rtype:  float
    """
    return (1 - norm.cdf(norm.ppf(1 - alpha / 2) / np.sqrt(information_fraction))) * 2


def group_sequential(x, y, spending_function='obrien_fleming', estimated_sample_size=None, alpha=0.05, cap=8):
    """ Group sequential method to determine whether to stop early.

    :param x: sample of a treatment group
    :type  x: pd.Series or array-like
    :param y: sample of a control group
    :type  y: pd.Series or array-like
    :param spending_function: name of the alpha spending function, currently supports only 'obrien_fleming'.
    :type  spending_function: str
    :param estimated_sample_size: sample size to be achieved towards the end of experiment
    :type  estimated_sample_size: int
    :param alpha: type-I error rate
    :type  alpha: float
    :param cap: upper bound of the adapted z-score
    :type  cap: int

    :return: results of type EarlyStoppingTestStatistics
    :rtype:  EarlyStoppingTestStatistics
    """

    # Coercing missing values to right format
    _x = np.array(x, dtype=float)
    _y = np.array(y, dtype=float)

    n_x = sample_size(_x)
    n_y = sample_size(_y)

    if not estimated_sample_size:
        information_fraction = 1.0
    else:
        information_fraction = min(1.0, (n_x + n_y) / estimated_sample_size)

    # alpha spending function
    if spending_function in ('obrien_fleming'):
        func = eval(spending_function)
    else:
        raise NotImplementedError
    alpha_new = func(information_fraction, alpha=alpha)

    # calculate the z-score bound
    bound = norm.ppf(1 - alpha_new / 2)
    # replace potential inf with an upper bound
    if bound == np.inf:
        bound = cap

    mu_x = np.nanmean(_x)
    mu_y = np.nanmean(_y)
    sigma_x = np.nanstd(_x)
    sigma_y = np.nanstd(_y)
    z = (mu_x - mu_y) / np.sqrt(sigma_x ** 2 / n_x + sigma_y ** 2 / n_y)

    if z > bound or z < -bound:
        stop = True
    else:
        stop = False

    return stop

fpr = 0

for r in range(n_iterations):

    x = np.random.normal(1, 1, N)
    y = np.random.normal(1, 1, N)

    for current_size in np.linspace(N/10, N, 10).astype(int):
        stopping = group_sequential(x[:current_size], y[:current_size], estimated_sample_size=2*N, alpha=0.05)
        if stopping:
            fpr += 1
            break

l, r = proportion_confint(count=fpr, nobs=n_iterations, alpha=0.10, method='wilson')
print(f"false positives: {fpr/n_iterations:.3f} ± {(r - l) / 2:.3f} is significantly higher than {alpha}")
```

</details>

	false positives: 0.070 ± 0.001 is significantly higher than 0.05

Итак, как и говорилось выше, этот способ не контролирует FPR так, как требует постановка задачи группового последовательного тестирования, а значит, миф о прямом применении функции расходования альфы пора развеять: так она не работает, и дальше вы увидите, что такой подход ненамного лучше самодельных ad-hoc поправок.

> **⚠️ Внимание**
>
> Пожалуйста, не используйте `expan` для последовательного тестирования: он завышает уровень ошибки I рода.

## Монте-Карло

<details>
<summary>Код</summary>

``` python
from collections import defaultdict


def monte_carlo(
    metric: str="normal",
    sampling: str="accurate",
    effect_size: float=0.10,
    aa_test: bool=True,
    N: int = N,
) -> pd.DataFrame:

    result = defaultdict(list)
    eff = 0 if aa_test else effect_size

    if metric == "normal":
        mu, sigma = 1, 1
    else:
        p = 0.10
        sigma = (p * (1 - p)) ** 0.5
        # for bernoulli rv sigma is less than for normal
        # so it's better to increase N to get similar power
        N *= int((sigma / p) ** 2)

    for _ in range(n_iterations):
        if metric == "normal":
            x = np.random.normal(mu, sigma, N)
            y = np.random.normal(mu+eff, sigma, N)
        else:
            x = np.random.choice(a=[0, 1], size=N, replace=True, p=[1 - p, p])
            y = np.random.choice(a=[0, 1], size=N, replace=True, p=[1 - p*(1+eff), p*(1+eff)])

        size = np.arange(1, N + 1)
        diff = (np.cumsum(y) / size) - (np.cumsum(x) / size)

        test = gavi.AlwaysValidInference(size=size, sigma2=sigma**2, estimate=diff, alpha=alpha)

        itermittent_analyses = np.linspace(N/10, N, 10).astype(int) - 1
        z_score = diff[itermittent_analyses] / np.sqrt(2 * sigma ** 2 / size[itermittent_analyses])

        result['No_Seq'].append(N if z_score[-1] > norm.ppf(1 - alpha) else None)

        if sampling == "accurate":

            result['GAVI'].append(stops_at(test.GAVI(), size))
            result['mSPRT'].append(stops_at(test.mSPRT(), size))
            result['StatSig_SPRT'].append(stops_at(test.StatSig_SPRT(), size))
            result['StatSig_v1'].append(stops_at(test.statsig_alpha_corrected_v1(), size))

            result['GST_linear'].append(stops_at(z_score > gst_linear, size[itermittent_analyses]))
            result['GST_quadratic'].append(stops_at(z_score > gst_quadratic, size[itermittent_analyses]))
            result['GST_cubic'].append(stops_at(z_score > gst_cubic, size[itermittent_analyses]))

        elif sampling == "undersampled":

            result['GAVI'].append(stops_at(test.GAVI(phi=N*7/5), size))
            # undersampling is the case, when the effect is larger than expected
            # so let's say effect ~ 7/5 times larger, 4 * (5/7)^2 ~ 2
            result['mSPRT'].append(stops_at(test.mSPRT(phi=2 * sigma**2 / diff**2), size))
            result['StatSig_SPRT'].append(stops_at(test.StatSig_SPRT(), size))
            result['StatSig_v1'].append(stops_at(test.statsig_alpha_corrected_v1(N=N*7/5), size))

            result['GST_linear'].append(stops_at(z_score > gst_linear_undersampled, size[itermittent_analyses]))
            result['GST_quadratic'].append(stops_at(z_score > gst_quadratic_undersampled, size[itermittent_analyses]))
            result['GST_cubic'].append(stops_at(z_score > gst_cubic_undersampled, size[itermittent_analyses]))

        elif sampling == "oversampled":

            result['GAVI'].append(stops_at(test.GAVI(phi=N*7/10), size))
            # oversmapling is the case, when the effect is lower than expected
            # so let's say effect ~ 7/10 times lower, 4 * (7/10)^2 ~ 8
            result['mSPRT'].append(stops_at(test.mSPRT(phi=8 * sigma**2 / diff**2), size))
            result['StatSig_SPRT'].append(stops_at(test.StatSig_SPRT(), size))
            result['StatSig_v1'].append(stops_at(test.statsig_alpha_corrected_v1(N=N*7/10), size))

            result['GST_linear'].append(stops_at(z_score > gst_linear_oversampled, size[itermittent_analyses]))
            result['GST_quadratic'].append(stops_at(z_score > gst_quadratic_oversampled, size[itermittent_analyses]))
            result['GST_cubic'].append(stops_at(z_score > gst_cubic_oversampled, size[itermittent_analyses]))

        else:
            raise ValueError("Unknown sampling method")

    # remove StatSig_v1 from Power comparison
    if not aa_test:
        result.pop('StatSig_v1')

    df = pd.DataFrame(result).agg(["count", "median"]).T.assign(
          PositiveRate=lambda x: (x["count"] / n_iterations).round(3)
        ).assign(
            SampleSize=lambda x: x["median"].astype(int)
        )[["PositiveRate", "SampleSize"]]

    return df


def plot_positive_rate(
    df: pd.DataFrame,
    aa_test: bool=True,
    sampling: str=None
):

    fig = go.Figure()

    if aa_test:
        error_const = round(3 * (alpha * (1 - alpha) / n_iterations) ** 0.5, 3)
    else:
        error_array = round(3 * (df["PositiveRate"] * (1 - df["PositiveRate"]) / n_iterations) ** 0.5, 3)

    fig.add_trace(go.Bar(
        x=df.index,
        y=df["PositiveRate"],
        marker_color=next(palette),
        error_y=dict(type='constant', value=error_const) if aa_test else dict(type='data', array=error_array),
    ))

    if aa_test:
        fig.add_hline(
            y=0.05,
            line_dash="dot",
            annotation_text="designed Type I error rate",
            annotation_position="top right"
        )

    title = (
        f"{'Correctness' if aa_test else 'Power'} of"
        f"{' ' + sampling if sampling else ''} Sequential Testing Design"
    )
    
    fig.update_layout(
        yaxis_title=f"{str(not aa_test)} Positive Rate",
        title={
            "x": 0.5,
            "text": title,
        },
        hovermode="x",
        template="plotly_dark",
    )

    fig.write_json(f"{title.replace(' ', '-').lower()}.json")

    fig.show()
```

</details>

### Непрерывная величина

Как видите, для GST границы рассчитываются заранее — под то число промежуточных анализов, которое ожидалось и фактически было проведено.
Мы рассчитаем границы для сценария с 10 промежуточными анализами, а также для дизайнов с перебором и недобором.

<details>
<summary>Код</summary>

``` python
gst_linear_undersampled = gatsby.GST(actual=10, expected=14, iuse=3, phi=1, alpha=alpha)
gst_quadratic_undersampled = gatsby.GST(actual=10, expected=14, iuse=3, phi=2, alpha=alpha)
gst_cubic_undersampled = gatsby.GST(actual=10, expected=14, iuse=3, phi=3, alpha=alpha)

gst_linear_oversampled = gatsby.GST(actual=10, expected=7, iuse=3, phi=1, alpha=alpha)
gst_quadratic_oversampled = gatsby.GST(actual=10, expected=7, iuse=3, phi=2, alpha=alpha)
gst_cubic_oversampled = gatsby.GST(actual=10, expected=7, iuse=3, phi=3, alpha=alpha)
```

</details>

#### Ложноположительные результаты

<details>
<summary>Код</summary>

``` python
df = monte_carlo(aa_test=True)
df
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

|               | PositiveRate | SampleSize |
|---------------|--------------|------------|
| No_Seq        | 0.051        | 500        |
| GAVI          | 0.018        | 221        |
| mSPRT         | 0.048        | 38         |
| StatSig_SPRT  | 0.026        | 43         |
| StatSig_v1    | 0.074        | 421        |
| GST_linear    | 0.051        | 300        |
| GST_quadratic | 0.050        | 400        |
| GST_cubic     | 0.051        | 400        |

</div>
<details>
<summary>Код</summary>

``` python
plot_positive_rate(df, aa_test=True)
```

</details>

{{< plotly obj=correctness-of-sequential-testing-design >}}

Сразу видно: поправка StatSig v1 оказалась ошибкой, все остальные методы держат $\alpha$ как нужно. Однако среди AVI только mSPRT выходит на достаточно высокий уровень, остальные дают меньше ложноположительных срабатываний, а это обычно признак более низкой статистической мощности — мы увидим это позже.

<details>
<summary>Код</summary>

``` python
monte_carlo(aa_test=True, sampling="undersampled")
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

|               | PositiveRate | SampleSize |
|---------------|--------------|------------|
| No_Seq        | 0.050        | 500        |
| GAVI          | 0.014        | 253        |
| mSPRT         | 0.043        | 38         |
| StatSig_SPRT  | 0.026        | 41         |
| StatSig_v1    | 0.015        | 451        |
| GST_linear    | 0.047        | 350        |
| GST_quadratic | 0.046        | 500        |
| GST_cubic     | 0.045        | 500        |

</div>
<details>
<summary>Код</summary>

``` python
df = monte_carlo(aa_test=True, sampling="oversampled")
df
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

|               | PositiveRate | SampleSize |
|---------------|--------------|------------|
| No_Seq        | 0.051        | 500        |
| GAVI          | 0.021        | 189        |
| mSPRT         | 0.046        | 35         |
| StatSig_SPRT  | 0.027        | 36         |
| StatSig_v1    | 0.187        | 378        |
| GST_linear    | 0.065        | 250        |
| GST_quadratic | 0.072        | 300        |
| GST_cubic     | 0.077        | 350        |

</div>
<details>
<summary>Код</summary>

``` python
plot_positive_rate(df, aa_test=True, sampling="oversampled")
```

</details>

{{< plotly obj=correctness-of-oversampled-sequential-testing-design >}}

1.  Перебор выборки — крепкий орешек для `GST`: в этом случае GST работает некорректно и завышает ошибку I рода. Здесь важно заметить разницу между `AVI` и `GST`: последний просто не рассчитан на перебор
2.  StatSig отличился: их версия v1 страдает и от недобора, и от перебора сильнее любого другого метода, а их реализация SPRT, напротив, полностью к ним устойчива и, если находит эффект, то находит быстро — хотя мощности ей, скорее всего, не хватит.
3.  Пока что mSPRT выглядит лучшим выбором: он очень быстро находит различия и срабатывает лишь чуть реже, чем должен.

#### Истинноположительные результаты

Пора сравнить мощность разных методов. Версию StatSig с поправкой альфы я дальше рассматривать не буду, так как это некорректная процедура

<details>
<summary>Код</summary>

``` python
df = monte_carlo(aa_test=False)
df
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

|               | PositiveRate | SampleSize |
|---------------|--------------|------------|
| No_Seq        | 0.474        | 500        |
| GAVI          | 0.222        | 285        |
| mSPRT         | 0.268        | 202        |
| StatSig_SPRT  | 0.188        | 230        |
| GST_linear    | 0.409        | 300        |
| GST_quadratic | 0.445        | 350        |
| GST_cubic     | 0.459        | 400        |

</div>
<details>
<summary>Код</summary>

``` python
plot_positive_rate(df, aa_test=False)
```

</details>

{{< plotly obj=power-of-sequential-testing-design >}}

<details>
<summary>Код</summary>

``` python
df = monte_carlo(aa_test=False, sampling="undersampled")
df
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

|               | PositiveRate | SampleSize |
|---------------|--------------|------------|
| No_Seq        | 0.478        | 500        |
| GAVI          | 0.211        | 306        |
| mSPRT         | 0.253        | 210        |
| StatSig_SPRT  | 0.190        | 233        |
| GST_linear    | 0.425        | 350        |
| GST_quadratic | 0.449        | 450        |
| GST_cubic     | 0.455        | 500        |

</div>
<details>
<summary>Код</summary>

``` python
plot_positive_rate(df, aa_test=False, sampling="undersampled")
```

</details>

{{< plotly obj=power-of-undersampled-sequential-testing-design >}}

<details>
<summary>Код</summary>

``` python
monte_carlo(aa_test=False, sampling="oversampled")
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

|               | PositiveRate | SampleSize |
|---------------|--------------|------------|
| No_Seq        | 0.476        | 500        |
| GAVI          | 0.236        | 268        |
| mSPRT         | 0.263        | 208        |
| StatSig_SPRT  | 0.190        | 233        |
| GST_linear    | 0.443        | 300        |
| GST_quadratic | 0.496        | 300        |
| GST_cubic     | 0.519        | 350        |

</div>

Итак, что видно по графикам и таблицам:

1.  все `AVI` (включая варианты с перебором) намного слабее даже GST с недобором, так что по мощности `GST` — безоговорочный победитель
2.  приятно, что у `GST` с недобором мощность снижается лишь незначительно, и то только для строгой функции расходования (Cubic), а для мягкой (Linear) она даже растёт
3.  Впрочем, если `AVI` всё же отвергает нулевую гипотезу, то в среднем делает это быстрее, чем `GST` (нужный размер выборки меньше)

### Конверсия

Помимо непрерывной метрики, рассмотрим долевую и посмотрим, как методы работают с конверсиями

#### Ложноположительные результаты

<details>
<summary>Код</summary>

``` python
df = monte_carlo(aa_test=True, metric="choice")
df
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

|               | PositiveRate | SampleSize |
|---------------|--------------|------------|
| No_Seq        | 0.050        | 4500       |
| GAVI          | 0.018        | 1913       |
| mSPRT         | 0.072        | 88         |
| StatSig_SPRT  | 0.044        | 60         |
| StatSig_v1    | 0.074        | 3796       |
| GST_linear    | 0.050        | 2700       |
| GST_quadratic | 0.049        | 3600       |
| GST_cubic     | 0.049        | 3600       |

</div>
<details>
<summary>Код</summary>

``` python
plot_positive_rate(df, aa_test=True, sampling="ratio")
```

</details>

{{< plotly obj=correctness-of-ratio-sequential-testing-design >}}

Как видите, помимо поправки альфы StatSig v1, которая снова в аутсайдерах, аппроксимация mSPRT недостаточно хороша для бернуллиевской случайной величины: для конверсий нужен другой подход. Здесь может пригодиться пакет `savvi` — это как раз основное назначение библиотеки: работа с неоднородными процессами Бернулли или Пуассона.
Как альтернативу можно взять функцию `sequential_p_value` из модуля `gavi` в `seqabpy`: это корректная процедура, следующая алгоритму M. Lindon и A. Malek из статьи [Anytime-Valid Inference For Multinomial Count Data (2022)](https://openreview.net/pdf?id=a4zg0jiuVi), хотя она может быть чуть менее мощной, чем реализация `savvi`, опирающаяся на ещё более свежие статьи.

<details>
<summary>Код</summary>

``` python
expected_probs = [0.5, 0.5]

# it's an asymptotic algorithm, so only numerators are compared
# assuming the denominators of convesrion are similar like in fair A/B test
actual_counts = [156, 212]

print(f"AVI p-value for Conversion: {gavi.sequential_p_value(actual_counts, expected_probs):.3f}")
```

</details>

    AVI p-value for Conversion: 0.075

<details>
<summary>Код</summary>

``` python
df = monte_carlo(aa_test=True, metric="choice", sampling="oversampled")
df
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

|               | PositiveRate | SampleSize |
|---------------|--------------|------------|
| No_Seq        | 0.051        | 4500       |
| GAVI          | 0.022        | 1620       |
| mSPRT         | 0.069        | 85         |
| StatSig_SPRT  | 0.045        | 61         |
| StatSig_v1    | 0.189        | 3377       |
| GST_linear    | 0.064        | 2250       |
| GST_quadratic | 0.072        | 2700       |
| GST_cubic     | 0.076        | 3150       |

</div>
<details>
<summary>Код</summary>

``` python
plot_positive_rate(df, aa_test=True, sampling="oversampled ratio")
```

</details>

{{< plotly obj=correctness-of-oversampled-ratio-sequential-testing-design >}}

График выше — просто чтобы убедить вас, что для конверсий `GST` с перебором тоже не работает. Не могу не подчеркнуть ещё раз: `GST` в дизайне с перебором — ошибка, хотя и гораздо меньшая, чем поправки альфы Statsig v1.

#### Истинноположительные результаты

Кратко сравним мощность для пары разных размеров эффекта

<details>
<summary>Код</summary>

``` python
df = monte_carlo(aa_test=False, metric="choice", effect_size=0.10)
df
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

|               | PositiveRate | SampleSize |
|---------------|--------------|------------|
| No_Seq        | 0.480        | 4500       |
| GAVI          | 0.240        | 2482       |
| mSPRT         | 0.310        | 1441       |
| StatSig_SPRT  | 0.226        | 1702       |
| GST_linear    | 0.420        | 2700       |
| GST_quadratic | 0.449        | 3150       |
| GST_cubic     | 0.460        | 3600       |

</div>
<details>
<summary>Код</summary>

``` python
plot_positive_rate(df, aa_test=False, sampling="ratio")
```

</details>

{{< plotly obj=power-of-ratio-sequential-testing-design >}}

<details>
<summary>Код</summary>

``` python
df = monte_carlo(aa_test=False, metric="choice", effect_size=0.2)
df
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

|               | PositiveRate | SampleSize |
|---------------|--------------|------------|
| No_Seq        | 0.930        | 4500       |
| GAVI          | 0.767        | 2127       |
| mSPRT         | 0.796        | 1593       |
| StatSig_SPRT  | 0.718        | 1923       |
| GST_linear    | 0.898        | 2250       |
| GST_quadratic | 0.915        | 2250       |
| GST_cubic     | 0.921        | 2700       |

</div>
<details>
<summary>Код</summary>

``` python
plot_positive_rate(df, aa_test=False, sampling="strong effect")
```

</details>

{{< plotly obj=power-of-strong-effect-sequential-testing-design >}}

С ростом размера эффекта относительная разница в мощности уменьшается, но можете проверить сами: при любом разумном размере эффекта `GST` превосходит `AVI`. Более того, даже на конверсиях, где метод `mSPRT` по сути не контролирует уровень ошибки I рода, он в итоге всё равно уступает `GST` в мощности.

# Заключение

В целом я бы сказал, что `GST` по-прежнему лучший фреймворк для последовательного тестирования, несмотря на все недавние публикации о передовых вариациях `AVI`.

Однако нужно сделать оговорку: хотя `AVI` заметно уступает в мощности, он отлично подходит для потокового мониторинга guardrail-метрик, а GST лучше для целевых метрик A/B-теста.

> **💡 Практический совет**
>
> Сочетая эти методологии, можно построить надёжный фреймворк последовательного тестирования и взять лучшее от обоих: быстро замечать серьёзные ухудшения в продукте с помощью `AVI` и надёжно находить приросты в ключевых метриках с помощью самой мощной процедуры — `GST`.

Ещё один важный момент — осознанно выбирать конкретную версию алгоритма, которую вы будете использовать.

Например, в экспериментах с недобором `GST` со строгими функциями расходования альфы вроде Cubic менее предпочтителен: недобор лучше сочетается с мягкими функциями расходования. Точно так же перебор с кубической функцией хуже, потому что сильнее завышает $\alpha$.

> **💡 Общее правило**
>
> Чем мягче функция расходования, тем быстрее обнаруживается эффект, но тем ниже мощность в конце эксперимента, что особенно заметно при небольших размерах эффекта.

Подводя итог этому объёмному посту, вот рекомендации по выбору фреймворка последовательного тестирования, собранные в одно дерево решений:

<!-- draw.io diagram -->
<div class="mxgraph" style="max-width:100%;border:1px solid transparent;" data-mxgraph="{&quot;highlight&quot;:&quot;#0000ff&quot;,&quot;lightbox&quot;:false,&quot;nav&quot;:true,&quot;resize&quot;:true,&quot;toolbar&quot;:&quot;zoom&quot;,&quot;edit&quot;:&quot;_blank&quot;,&quot;xml&quot;:&quot;&lt;mxfile host=\&quot;ac.draw.io\&quot; agent=\&quot;Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36\&quot; version=\&quot;25.0.3\&quot;&gt;\n  &lt;diagram name=\&quot;Page-1\&quot; id=\&quot;10a91c8b-09ff-31b1-d368-03940ed4cc9e\&quot;&gt;\n    &lt;mxGraphModel dx=\&quot;1985\&quot; dy=\&quot;1050\&quot; grid=\&quot;1\&quot; gridSize=\&quot;10\&quot; guides=\&quot;1\&quot; tooltips=\&quot;1\&quot; connect=\&quot;1\&quot; arrows=\&quot;1\&quot; fold=\&quot;1\&quot; page=\&quot;1\&quot; pageScale=\&quot;1\&quot; pageWidth=\&quot;1100\&quot; pageHeight=\&quot;850\&quot; background=\&quot;none\&quot; math=\&quot;0\&quot; shadow=\&quot;0\&quot;&gt;\n      &lt;root&gt;\n        &lt;mxCell id=\&quot;0\&quot; /&gt;\n        &lt;mxCell id=\&quot;1\&quot; parent=\&quot;0\&quot; /&gt;\n        &lt;mxCell id=\&quot;BCZGtb4ARAkY1Pyahnf2-1\&quot; value=\&quot;\&quot; style=\&quot;rounded=1;whiteSpace=wrap;html=1;strokeColor=#9B9C9D;glass=0;shadow=0;fillColor=#9B9C9D;\&quot; vertex=\&quot;1\&quot; parent=\&quot;1\&quot;&gt;\n          &lt;mxGeometry x=\&quot;60\&quot; y=\&quot;10\&quot; width=\&quot;950\&quot; height=\&quot;830\&quot; as=\&quot;geometry\&quot; /&gt;\n        &lt;/mxCell&gt;\n        &lt;mxCell id=\&quot;62893188c0fa7362-1\&quot; value=\&quot;Data is supplied in a streaming manner\&quot; style=\&quot;whiteSpace=wrap;html=1;rounded=1;shadow=1;labelBackgroundColor=none;strokeWidth=1;fontFamily=Verdana;fontSize=12;align=center;\&quot; parent=\&quot;1\&quot; vertex=\&quot;1\&quot;&gt;\n          &lt;mxGeometry x=\&quot;590\&quot; y=\&quot;30\&quot; width=\&quot;120\&quot; height=\&quot;60\&quot; as=\&quot;geometry\&quot; /&gt;\n        &lt;/mxCell&gt;\n        &lt;mxCell id=\&quot;62893188c0fa7362-2\&quot; value=\&quot;Sample size unknown\&quot; style=\&quot;whiteSpace=wrap;html=1;rounded=1;shadow=1;labelBackgroundColor=none;strokeWidth=1;fontFamily=Verdana;fontSize=12;align=center;\&quot; parent=\&quot;1\&quot; vertex=\&quot;1\&quot;&gt;\n          &lt;mxGeometry x=\&quot;350\&quot; y=\&quot;140\&quot; width=\&quot;120\&quot; height=\&quot;60\&quot; as=\&quot;geometry\&quot; /&gt;\n        &lt;/mxCell&gt;\n        &lt;mxCell id=\&quot;62893188c0fa7362-5\&quot; value=\&quot;No\&quot; style=\&quot;rounded=0;html=1;labelBackgroundColor=none;startArrow=none;startFill=0;startSize=5;endArrow=classic;endFill=1;endSize=5;jettySize=auto;orthogonalLoop=1;strokeWidth=1;fontFamily=Verdana;fontSize=12;exitX=0.108;exitY=1;exitDx=0;exitDy=0;exitPerimeter=0;\&quot; parent=\&quot;1\&quot; source=\&quot;62893188c0fa7362-1\&quot; target=\&quot;62893188c0fa7362-2\&quot; edge=\&quot;1\&quot;&gt;\n          &lt;mxGeometry x=\&quot;-0.2051\&quot; y=\&quot;-17\&quot; relative=\&quot;1\&quot; as=\&quot;geometry\&quot;&gt;\n            &lt;mxPoint as=\&quot;offset\&quot; /&gt;\n          &lt;/mxGeometry&gt;\n        &lt;/mxCell&gt;\n        &lt;mxCell id=\&quot;62893188c0fa7362-8\&quot; value=\&quot;Only upper bound for observations number is known\&quot; style=\&quot;whiteSpace=wrap;html=1;rounded=1;shadow=1;labelBackgroundColor=none;strokeWidth=1;fontFamily=Verdana;fontSize=12;align=center;\&quot; parent=\&quot;1\&quot; vertex=\&quot;1\&quot;&gt;\n          &lt;mxGeometry x=\&quot;110\&quot; y=\&quot;410\&quot; width=\&quot;120\&quot; height=\&quot;60\&quot; as=\&quot;geometry\&quot; /&gt;\n        &lt;/mxCell&gt;\n        &lt;mxCell id=\&quot;62893188c0fa7362-9\&quot; value=\&quot;There are many intermittent analyses (&amp;amp;gt;30)&amp;amp;nbsp;\&quot; style=\&quot;whiteSpace=wrap;html=1;rounded=1;shadow=1;labelBackgroundColor=none;strokeWidth=1;fontFamily=Verdana;fontSize=12;align=center;\&quot; parent=\&quot;1\&quot; vertex=\&quot;1\&quot;&gt;\n          &lt;mxGeometry x=\&quot;590\&quot; y=\&quot;250\&quot; width=\&quot;120\&quot; height=\&quot;60\&quot; as=\&quot;geometry\&quot; /&gt;\n        &lt;/mxCell&gt;\n        &lt;mxCell id=\&quot;62893188c0fa7362-10\&quot; value=\&quot;&amp;lt;span&amp;gt;Always Valid Inference (AVI)&amp;lt;/span&amp;gt;\&quot; style=\&quot;whiteSpace=wrap;html=1;rounded=0;shadow=1;labelBackgroundColor=none;strokeWidth=2;fontFamily=Verdana;fontSize=12;align=center;fillColor=#dae8fc;strokeColor=#6c8ebf;\&quot; parent=\&quot;1\&quot; vertex=\&quot;1\&quot;&gt;\n          &lt;mxGeometry x=\&quot;850\&quot; y=\&quot;140\&quot; width=\&quot;120\&quot; height=\&quot;60\&quot; as=\&quot;geometry\&quot; /&gt;\n        &lt;/mxCell&gt;\n        &lt;mxCell id=\&quot;62893188c0fa7362-13\&quot; value=\&quot;Large-scale effect is expected from the experiment\&quot; style=\&quot;whiteSpace=wrap;html=1;rounded=1;shadow=1;labelBackgroundColor=none;strokeWidth=1;fontFamily=Verdana;fontSize=12;align=center;\&quot; parent=\&quot;1\&quot; vertex=\&quot;1\&quot;&gt;\n          &lt;mxGeometry x=\&quot;110\&quot; y=\&quot;570\&quot; width=\&quot;120\&quot; height=\&quot;60\&quot; as=\&quot;geometry\&quot; /&gt;\n        &lt;/mxCell&gt;\n        &lt;mxCell id=\&quot;62893188c0fa7362-14\&quot; value=\&quot;No\&quot; style=\&quot;rounded=0;html=1;labelBackgroundColor=none;startArrow=none;startFill=0;startSize=5;endArrow=classic;endFill=1;endSize=5;jettySize=auto;orthogonalLoop=1;strokeWidth=1;fontFamily=Verdana;fontSize=12;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;\&quot; parent=\&quot;1\&quot; source=\&quot;eBBfYNGfGk0e3oGPA11c-2\&quot; target=\&quot;62893188c0fa7362-8\&quot; edge=\&quot;1\&quot;&gt;\n          &lt;mxGeometry x=\&quot;0.1111\&quot; y=\&quot;-20\&quot; relative=\&quot;1\&quot; as=\&quot;geometry\&quot;&gt;\n            &lt;mxPoint as=\&quot;offset\&quot; /&gt;\n          &lt;/mxGeometry&gt;\n        &lt;/mxCell&gt;\n        &lt;mxCell id=\&quot;62893188c0fa7362-15\&quot; value=\&quot;Yes\&quot; style=\&quot;rounded=0;html=1;labelBackgroundColor=none;startArrow=none;startFill=0;startSize=5;endArrow=classic;endFill=1;endSize=5;jettySize=auto;orthogonalLoop=1;strokeWidth=1;fontFamily=Verdana;fontSize=12;exitX=1;exitY=1;exitDx=0;exitDy=0;entryX=0;entryY=0;entryDx=0;entryDy=0;\&quot; parent=\&quot;1\&quot; source=\&quot;62893188c0fa7362-2\&quot; target=\&quot;62893188c0fa7362-9\&quot; edge=\&quot;1\&quot;&gt;\n          &lt;mxGeometry x=\&quot;-0.2\&quot; y=\&quot;14\&quot; relative=\&quot;1\&quot; as=\&quot;geometry\&quot;&gt;\n            &lt;mxPoint as=\&quot;offset\&quot; /&gt;\n          &lt;/mxGeometry&gt;\n        &lt;/mxCell&gt;\n        &lt;mxCell id=\&quot;62893188c0fa7362-16\&quot; value=\&quot;Yes\&quot; style=\&quot;rounded=0;html=1;labelBackgroundColor=none;startArrow=none;startFill=0;endArrow=classic;endFill=1;jettySize=auto;orthogonalLoop=1;strokeWidth=1;fontFamily=Verdana;fontSize=12;exitX=0.933;exitY=1.017;exitDx=0;exitDy=0;exitPerimeter=0;strokeColor=default;entryX=0;entryY=0;entryDx=0;entryDy=0;\&quot; parent=\&quot;1\&quot; source=\&quot;62893188c0fa7362-1\&quot; target=\&quot;62893188c0fa7362-10\&quot; edge=\&quot;1\&quot;&gt;\n          &lt;mxGeometry x=\&quot;-0.0325\&quot; y=\&quot;11\&quot; relative=\&quot;1\&quot; as=\&quot;geometry\&quot;&gt;\n            &lt;mxPoint x=\&quot;1\&quot; as=\&quot;offset\&quot; /&gt;\n            &lt;mxPoint x=\&quot;810\&quot; y=\&quot;220\&quot; as=\&quot;sourcePoint\&quot; /&gt;\n            &lt;mxPoint x=\&quot;880\&quot; y=\&quot;110\&quot; as=\&quot;targetPoint\&quot; /&gt;\n          &lt;/mxGeometry&gt;\n        &lt;/mxCell&gt;\n        &lt;mxCell id=\&quot;62893188c0fa7362-19\&quot; value=\&quot;No\&quot; style=\&quot;rounded=0;html=1;labelBackgroundColor=none;startArrow=none;startFill=0;startSize=5;endArrow=classic;endFill=1;endSize=5;jettySize=auto;orthogonalLoop=1;strokeWidth=1;fontFamily=Verdana;fontSize=12;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;\&quot; parent=\&quot;1\&quot; source=\&quot;62893188c0fa7362-8\&quot; target=\&quot;62893188c0fa7362-13\&quot; edge=\&quot;1\&quot;&gt;\n          &lt;mxGeometry x=\&quot;-0.2857\&quot; y=\&quot;-20\&quot; relative=\&quot;1\&quot; as=\&quot;geometry\&quot;&gt;\n            &lt;mxPoint as=\&quot;offset\&quot; /&gt;\n            &lt;mxPoint x=\&quot;190\&quot; y=\&quot;570\&quot; as=\&quot;targetPoint\&quot; /&gt;\n          &lt;/mxGeometry&gt;\n        &lt;/mxCell&gt;\n        &lt;mxCell id=\&quot;62893188c0fa7362-21\&quot; value=\&quot;&amp;lt;span&amp;gt;Classic GST with permissive alpha spending function&amp;lt;/span&amp;gt;\&quot; style=\&quot;whiteSpace=wrap;html=1;rounded=0;shadow=1;labelBackgroundColor=none;strokeWidth=2;fontFamily=Verdana;fontSize=12;align=center;fillColor=#d5e8d4;strokeColor=#82b366;\&quot; parent=\&quot;1\&quot; vertex=\&quot;1\&quot;&gt;\n          &lt;mxGeometry x=\&quot;390\&quot; y=\&quot;490\&quot; width=\&quot;120\&quot; height=\&quot;60\&quot; as=\&quot;geometry\&quot; /&gt;\n        &lt;/mxCell&gt;\n        &lt;mxCell id=\&quot;62893188c0fa7362-22\&quot; value=\&quot;Classic GST&amp;lt;br&amp;gt;with strict alpha spending function\&quot; style=\&quot;whiteSpace=wrap;html=1;rounded=0;shadow=1;labelBackgroundColor=none;strokeWidth=2;fontFamily=Verdana;fontSize=12;align=center;fillColor=#d5e8d4;strokeColor=#82b366;\&quot; parent=\&quot;1\&quot; vertex=\&quot;1\&quot;&gt;\n          &lt;mxGeometry x=\&quot;110\&quot; y=\&quot;730\&quot; width=\&quot;120\&quot; height=\&quot;60\&quot; as=\&quot;geometry\&quot; /&gt;\n        &lt;/mxCell&gt;\n        &lt;mxCell id=\&quot;62893188c0fa7362-25\&quot; value=\&quot;Yes\&quot; style=\&quot;rounded=0;html=1;labelBackgroundColor=none;startArrow=none;startFill=0;startSize=5;endArrow=classic;endFill=1;endSize=5;jettySize=auto;orthogonalLoop=1;strokeWidth=1;fontFamily=Verdana;fontSize=12;exitX=1;exitY=0.5;exitDx=0;exitDy=0;entryX=0;entryY=0;entryDx=0;entryDy=0;\&quot; parent=\&quot;1\&quot; source=\&quot;62893188c0fa7362-8\&quot; target=\&quot;62893188c0fa7362-21\&quot; edge=\&quot;1\&quot;&gt;\n          &lt;mxGeometry x=\&quot;0.1373\&quot; y=\&quot;16\&quot; relative=\&quot;1\&quot; as=\&quot;geometry\&quot;&gt;\n            &lt;mxPoint as=\&quot;offset\&quot; /&gt;\n            &lt;mxPoint x=\&quot;245.71428571428578\&quot; y=\&quot;605\&quot; as=\&quot;sourcePoint\&quot; /&gt;\n          &lt;/mxGeometry&gt;\n        &lt;/mxCell&gt;\n        &lt;mxCell id=\&quot;62893188c0fa7362-26\&quot; value=\&quot;No\&quot; style=\&quot;rounded=0;html=1;labelBackgroundColor=none;startArrow=none;startFill=0;startSize=5;endArrow=classic;endFill=1;endSize=5;jettySize=auto;orthogonalLoop=1;strokeWidth=1;fontFamily=Verdana;fontSize=12;exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;\&quot; parent=\&quot;1\&quot; source=\&quot;62893188c0fa7362-13\&quot; target=\&quot;62893188c0fa7362-22\&quot; edge=\&quot;1\&quot;&gt;\n          &lt;mxGeometry x=\&quot;0.0033\&quot; y=\&quot;-12\&quot; relative=\&quot;1\&quot; as=\&quot;geometry\&quot;&gt;\n            &lt;mxPoint as=\&quot;offset\&quot; /&gt;\n          &lt;/mxGeometry&gt;\n        &lt;/mxCell&gt;\n        &lt;mxCell id=\&quot;62893188c0fa7362-27\&quot; value=\&quot;Yes\&quot; style=\&quot;rounded=0;html=1;labelBackgroundColor=none;startArrow=none;startFill=0;startSize=5;endArrow=classic;endFill=1;endSize=5;jettySize=auto;orthogonalLoop=1;strokeWidth=1;fontFamily=Verdana;fontSize=12;entryX=0;entryY=1;entryDx=0;entryDy=0;exitX=1;exitY=0.5;exitDx=0;exitDy=0;\&quot; parent=\&quot;1\&quot; source=\&quot;62893188c0fa7362-13\&quot; target=\&quot;62893188c0fa7362-21\&quot; edge=\&quot;1\&quot;&gt;\n          &lt;mxGeometry x=\&quot;0.1373\&quot; y=\&quot;16\&quot; relative=\&quot;1\&quot; as=\&quot;geometry\&quot;&gt;\n            &lt;mxPoint as=\&quot;offset\&quot; /&gt;\n            &lt;mxPoint x=\&quot;250\&quot; y=\&quot;600\&quot; as=\&quot;sourcePoint\&quot; /&gt;\n          &lt;/mxGeometry&gt;\n        &lt;/mxCell&gt;\n        &lt;mxCell id=\&quot;f_bxW6br7S2beZE4IyPl-2\&quot; value=\&quot;Yes\&quot; style=\&quot;rounded=0;html=1;labelBackgroundColor=none;startArrow=none;startFill=0;startSize=5;endArrow=classic;endFill=1;endSize=5;jettySize=auto;orthogonalLoop=1;strokeWidth=1;fontFamily=Verdana;fontSize=12;entryX=0;entryY=1;entryDx=0;entryDy=0;exitX=1.025;exitY=0.133;exitDx=0;exitDy=0;exitPerimeter=0;\&quot; parent=\&quot;1\&quot; source=\&quot;62893188c0fa7362-9\&quot; target=\&quot;62893188c0fa7362-10\&quot; edge=\&quot;1\&quot;&gt;\n          &lt;mxGeometry x=\&quot;-0.0325\&quot; y=\&quot;11\&quot; relative=\&quot;1\&quot; as=\&quot;geometry\&quot;&gt;\n            &lt;mxPoint x=\&quot;1\&quot; as=\&quot;offset\&quot; /&gt;\n            &lt;mxPoint x=\&quot;710\&quot; y=\&quot;270\&quot; as=\&quot;sourcePoint\&quot; /&gt;\n            &lt;mxPoint x=\&quot;780\&quot; y=\&quot;300\&quot; as=\&quot;targetPoint\&quot; /&gt;\n          &lt;/mxGeometry&gt;\n        &lt;/mxCell&gt;\n        &lt;mxCell id=\&quot;f_bxW6br7S2beZE4IyPl-4\&quot; value=\&quot;&amp;lt;span&amp;gt;Simple Bonferroni Correction&amp;lt;/span&amp;gt;\&quot; style=\&quot;whiteSpace=wrap;html=1;rounded=0;shadow=1;labelBackgroundColor=none;strokeWidth=2;fontFamily=Verdana;fontSize=12;align=center;fillColor=#e1d5e7;strokeColor=#9673a6;\&quot; parent=\&quot;1\&quot; vertex=\&quot;1\&quot;&gt;\n          &lt;mxGeometry x=\&quot;850\&quot; y=\&quot;360\&quot; width=\&quot;120\&quot; height=\&quot;60\&quot; as=\&quot;geometry\&quot; /&gt;\n        &lt;/mxCell&gt;\n        &lt;mxCell id=\&quot;f_bxW6br7S2beZE4IyPl-5\&quot; value=\&quot;No\&quot; style=\&quot;rounded=0;html=1;labelBackgroundColor=none;startArrow=none;startFill=0;startSize=5;endArrow=classic;endFill=1;endSize=5;jettySize=auto;orthogonalLoop=1;strokeWidth=1;fontFamily=Verdana;fontSize=12;exitX=1;exitY=1;exitDx=0;exitDy=0;entryX=0;entryY=0.5;entryDx=0;entryDy=0;\&quot; parent=\&quot;1\&quot; source=\&quot;62893188c0fa7362-9\&quot; target=\&quot;f_bxW6br7S2beZE4IyPl-4\&quot; edge=\&quot;1\&quot;&gt;\n          &lt;mxGeometry x=\&quot;-0.2\&quot; y=\&quot;-14\&quot; relative=\&quot;1\&quot; as=\&quot;geometry\&quot;&gt;\n            &lt;mxPoint as=\&quot;offset\&quot; /&gt;\n            &lt;mxPoint x=\&quot;740\&quot; y=\&quot;400\&quot; as=\&quot;sourcePoint\&quot; /&gt;\n            &lt;mxPoint x=\&quot;670\&quot; y=\&quot;470\&quot; as=\&quot;targetPoint\&quot; /&gt;\n          &lt;/mxGeometry&gt;\n        &lt;/mxCell&gt;\n        &lt;mxCell id=\&quot;eBBfYNGfGk0e3oGPA11c-2\&quot; value=\&quot;Is there a need to run a test for an arbitrary long time\&quot; style=\&quot;whiteSpace=wrap;html=1;rounded=1;shadow=1;labelBackgroundColor=none;strokeWidth=1;fontFamily=Verdana;fontSize=12;align=center;\&quot; parent=\&quot;1\&quot; vertex=\&quot;1\&quot;&gt;\n          &lt;mxGeometry x=\&quot;110\&quot; y=\&quot;250\&quot; width=\&quot;120\&quot; height=\&quot;60\&quot; as=\&quot;geometry\&quot; /&gt;\n        &lt;/mxCell&gt;\n        &lt;mxCell id=\&quot;eBBfYNGfGk0e3oGPA11c-3\&quot; value=\&quot;No\&quot; style=\&quot;rounded=0;html=1;labelBackgroundColor=none;startArrow=none;startFill=0;startSize=5;endArrow=classic;endFill=1;endSize=5;jettySize=auto;orthogonalLoop=1;strokeWidth=1;fontFamily=Verdana;fontSize=12;exitX=0;exitY=1;exitDx=0;exitDy=0;entryX=1;entryY=0;entryDx=0;entryDy=0;\&quot; parent=\&quot;1\&quot; source=\&quot;62893188c0fa7362-2\&quot; target=\&quot;eBBfYNGfGk0e3oGPA11c-2\&quot; edge=\&quot;1\&quot;&gt;\n          &lt;mxGeometry x=\&quot;-0.2\&quot; y=\&quot;-14\&quot; relative=\&quot;1\&quot; as=\&quot;geometry\&quot;&gt;\n            &lt;mxPoint as=\&quot;offset\&quot; /&gt;\n            &lt;mxPoint x=\&quot;470\&quot; y=\&quot;245\&quot; as=\&quot;sourcePoint\&quot; /&gt;\n            &lt;mxPoint x=\&quot;340\&quot; y=\&quot;460\&quot; as=\&quot;targetPoint\&quot; /&gt;\n          &lt;/mxGeometry&gt;\n        &lt;/mxCell&gt;\n        &lt;mxCell id=\&quot;eBBfYNGfGk0e3oGPA11c-4\&quot; value=\&quot;Yes\&quot; style=\&quot;rounded=0;html=1;labelBackgroundColor=none;startArrow=none;startFill=0;startSize=5;endArrow=classic;endFill=1;endSize=5;jettySize=auto;orthogonalLoop=1;strokeWidth=1;fontFamily=Verdana;fontSize=12;exitX=1;exitY=0.5;exitDx=0;exitDy=0;entryX=0;entryY=0.5;entryDx=0;entryDy=0;\&quot; parent=\&quot;1\&quot; source=\&quot;eBBfYNGfGk0e3oGPA11c-2\&quot; target=\&quot;62893188c0fa7362-9\&quot; edge=\&quot;1\&quot;&gt;\n          &lt;mxGeometry x=\&quot;-0.027\&quot; y=\&quot;20\&quot; relative=\&quot;1\&quot; as=\&quot;geometry\&quot;&gt;\n            &lt;mxPoint as=\&quot;offset\&quot; /&gt;\n            &lt;mxPoint x=\&quot;480\&quot; y=\&quot;210\&quot; as=\&quot;sourcePoint\&quot; /&gt;\n            &lt;mxPoint x=\&quot;600\&quot; y=\&quot;275\&quot; as=\&quot;targetPoint\&quot; /&gt;\n          &lt;/mxGeometry&gt;\n        &lt;/mxCell&gt;\n      &lt;/root&gt;\n    &lt;/mxGraphModel&gt;\n  &lt;/diagram&gt;\n&lt;/mxfile&gt;\n&quot;}"></div>
<script type="text/javascript" src="https://viewer.diagrams.net/js/viewer-static.min.js"></script>

# Источники

 [`seqabpy`](https://github.com/NPodlozhniy/seqabpy) — open source библиотека, которая отлично подходит для `GST` и `AVI` на Python. Помимо самой функциональности, в docstring'ах её функций указаны все оригинальные статьи, на которые она опирается, так что с первоисточниками можно познакомиться напрямую.

Похожие посты были у Booking и Spotify, но деталями реализации они не делятся: читать их стоит, чтобы глубже разобраться в теме, а вот применить на практике вряд ли получится:

 - [Spotify: выбор фреймворка последовательного тестирования](https://engineering.atspotify.com/2023/03/choosing-sequential-testing-framework-comparisons-and-discussions/)
 - [Последовательное тестирование в Booking](https://booking.ai/sequential-testing-at-booking-com-650954a569c7)
 