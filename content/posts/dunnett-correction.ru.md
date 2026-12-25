---
title: "Поправка Даннетта для ABC-тестов"
author: "Никита Подложный"
summary: "Повысьте мощность многовариантных тестов и раскатывайте эксперименты гораздо быстрее"
date: "2024-07-28"
format:
    hugo-md:
        output-file: "dunnett-correction.md"
        html-math-method: katex
        code-fold: true
jupyter: python3
execute:
    enabled: true
    cache: true
---

## Введение

В HomeBuddy мы запускаем множество A/B-тестов, чтобы улучшать путь клиента.
Большая часть усилий приходится на онбординг-воронку, поэтому основные метрики — конверсии по шагам этой воронки.
Обычно мы проектируем многовариантные тесты с несколькими тестовыми группами, которые отражают немного разные вариации (часто в плане самого дизайна) стоящей за ними бизнес-гипотезы.
Как бы вы ни проводили эксперименты, вам нужна точная и мощная процедура, поэтому мы применяем поправку Даннетта во всех экспериментах, где нужно выжать из A/B-движка максимум мощности.
Интересно, что это такое?

### Что нужно знать заранее

Предполагается, что у читателя есть опыт работы с Python и его основными библиотеками для анализа данных.
Ноутбук написан на Python 3.11.4, и, чтобы результаты были воспроизводимы, вот список конкретных пакетов, которые используются в статье, с указанием версий.

<details>
<summary>Код</summary>

``` python
pip install --quiet --upgrade numpy==1.25.2 scipy==1.11.2 statsmodels==0.14.0 podlozhnyy_module==2.4b0
```

</details>

## Постановка задачи

Представим, что мы хотим оптимизировать онбординг-воронку какого-то продукта, применив новую бизнес-идею.
Полагаться только на экспертную оценку мы не хотим, поэтому сначала проектируем A/B-тест.
Целевая метрика — некая абстрактная конверсия, и мы проводим классический A/B-тест с одной тестовой группой.

Не секрет, что в таком сценарии лучшая практика — стандартный Z-тест для независимых долей

$$ Z = \frac{\hat{p}_1 - \hat{p}_2}{\sqrt{P(1 - P)(\frac{1}{n_1} + \frac{1}{n_2})}} \space\text{,where}\space P  = \frac{\hat{p}_1n_1 + \hat{p}_2n_2}{n_1 + n_2} $$

При верной нулевой гипотезе статистика имеет стандартное нормальное распределение

$$ Z \stackrel{H_0}{\sim} \mathbb{N}(0, 1) $$

<details>
<summary>Код</summary>

``` python
import numpy as np

from scipy.stats import binom
from statsmodels.stats.proportion import proportions_ztest, proportion_confint
```

</details>

В Python есть несколько реализаций классического Z-теста, и у каждой свои достоинства, но в этот раз я использую собственную реализацию, чтобы во всей статье был единый интерфейс для всех критериев.

<details>
<summary>Код</summary>

``` python
from podlozhnyy_module.abtesting import Dunnett, Ztest
```

</details>

### Интерфейс

Чтобы быстро проверить, что метод работает как надо, и заодно познакомить вас с его интерфейсом, зададим игрушечный эксперимент

`input` должен содержать как минимум три списка:

-   `base` — базовое событие, знаменатель конверсии
-   `target` — целевое событие, числитель конверсии
-   `groups` — названия вариантов эксперимента

Кроме того, задаётся `variant`, чтобы явно указать, на какой группе мы фокусируемся (это имеет смысл в многовариантных тестах)

<details>
<summary>Код</summary>

``` python
input = {
    "base": [
        480,
        437,
    ],
    "target": [
        32,
        37,
    ],
    "groups": [
        "test",
        "control",
    ],
    "variant": "test",
}
```

</details>

Функциональность написана по известным принципам ООП, так что эксперимент — это не отдельная функция, а класс, который помимо словаря `input` принимает ключи соответствующих сущностей.

<details>
<summary>Код</summary>

``` python
test = Ztest(input, base="base", target="target", groups="groups", variant="variant")

print(f"p-value: {test.variant_pvalue(alternative='less'):.3f}, Z-statistic: {test.statistic[0]:.3f}")
```

</details>

    p-value: 0.151, Z-statistic: -1.032

Для быстрой проверки результаты можно сравнить с выводом известного пакета `statsmodels`.

<details>
<summary>Код</summary>

``` python
count = input["target"]
nobs = input["base"]
stat, pval = proportions_ztest(count, nobs, alternative='smaller')
print('p-value: {0:0.3f}, Z-statistic: {1:0.3f}'.format(pval, stat))
```

</details>

    p-value: 0.151, Z-statistic: -1.032

Числа совпадают, и теперь можно переходить к основной теме.

## Теория

Базовый Z-тест часто вполне подходит для анализа A/B-теста, но когда речь заходит о множественной проверке гипотез, он перестаёт отвечать настоящим требованиям к статистическому методу.
Надеюсь, вы понимаете, в чём проблема, если в тесте $n$ независимых метрик: если для каждой из них задать допустимый уровень ошибки I рода $\alpha$, то общая вероятность получить хотя бы одно значимое различие (её называют FWER) при верной нулевой гипотезе (то есть когда различий между группами по построению нет) будет равна не $\alpha$, а $1 - (1 - \alpha)^n$, что полностью обесценивает процедуру.

Возможны два сценария: либо у нас несколько метрик, которые мы хотим сравнить между тестовой и контрольной группами, либо несколько тестовых групп, в которых на клиентов действуют разные изменения.
Первая задача встречается гораздо чаще и имеет массу решений, а вторую в бизнесе часто упускают из виду и решают её, как правило, теми же процедурами.
Если вы применяете хоть какие-то поправки на множественные сравнения, вы уже впереди 80% команд, которые этого не делают. Но я хочу показать, что второй сценарий нужно обрабатывать иначе — так из экспериментов можно извлечь больше.

[Тест Даннетта](https://en.wikipedia.org/wiki/Dunnett%27s_test) — процедура множественных сравнений, разработанная специально для сравнения каждой из нескольких тестовых групп с одной контрольной; расширенная версия оригинальной [статьи](https://www.jstor.org/stable/2528490?origin=crossref) вышла в 1964 году. Тест Даннетта — не какая-то обособленная процедура, а скорее расширение монументального t-теста Стьюдента для специального дизайна, где каждая тестовая группа сравнивается с одной контрольной, и это используется, чтобы учесть зависимости между сравнениями. Для долей это Z-тест, поскольку для биномиального распределения не нужно отдельно оценивать дисперсию помимо вероятности успеха.

Главный трюк — считать дисперсию по-другому. Напомню, что в стандартной процедуре статистика выглядит так

$$ Z = \frac{\hat{p}_1 - \hat{p}_2}{S\sqrt{\frac{1}{n_1} + \frac{1}{n_2}}} $$

где $S$ — оценка стандартной ошибки, равная квадратному корню из дисперсии объединённой выборки $\sigma^2 = P(1 - P)$

Статистика теста Даннетта для каждой тестовой группы выглядит точно так же, разница только в том, как считается дисперсия.
В общем случае для $n$ тестовых групп и одной контрольной группы $i=0$ с наблюдениями $(X_0, .. X_{N_i})$ размера $N_i$ каждая формула такая:

$$ S^{2} = \frac{\sum_{i=0}^{n}S_i^2}{df} = \frac{\sum_{i=0}^{n}\sum_{j=1}^{N_i}(X_{ij} - \bar{X_i})^2}{df} = \frac{\sum_{i=0}^{n}\sum_{j=1}^{N_i}X_{ij}^2 - n\bar{X_i}^2}{df} $$

где $df$ — число степеней свободы

$$ df = \sum_{i=0}^{n}N_{i} - (n + 1) $$

Для долей эта «объединённая» (pooled) дисперсия упрощается ещё сильнее, а остальная часть вычислений остаётся точно такой же

$$ S^{2} = \frac{\sum_{i=0}^{n}{N_i\bar{p_i}(1 - \bar{p_i})}}{df} $$

## Классический A/B-тест {#canonical-ab-test}

Прежде всего, чтобы убедиться в точности, нужно сравнить этот специальный критерий с классическим там, где применимы оба, — в стандартном A/B-тесте.
Чем хороши доли — данные для них можно симулировать в мгновение ока, так что настроим симуляцию и с помощью метода Монте-Карло проверим две вещи:

-   корректность — критерий должен соблюдать заданный уровень значимости, то есть в A/A-сравнении ошибка I рода должна возникать в $\alpha$ процентах экспериментов
-   мощность — из теории следует, что в случае всего двух групп тест Даннетта совпадает с классическим Z-тестом, так что проверим реализацию на деле?

Помимо точечной оценки доли ложноположительных результатов (FPR) предлагаю строить 90% доверительный интервал, чтобы сравнения были точнее

<details>
<summary>Код</summary>

``` python
def generate_sample(size: int, prob: float) -> int:
    """
    Return the number of target events
    """
    return binom(n=size, p=prob).rvs()
```

</details>

### Корректность в A/A

<details>
<summary>Код</summary>

``` python
np.random.seed(2024)

alpha = 0.05
n_iterations = 1000
p_general = 0.1

input = dict.fromkeys(["base", "target", "names", "variant"])
input["names"] = ["A", "B"]
input["variant"] = "B"

for size in map(int, [1e2, 1e3, 1e4]):

    dunnett_positives = 0
    z_positives = 0

    for i in range(n_iterations):

        input["base"] = [size, size]
        input["target"] = [generate_sample(size, p_general), generate_sample(size, p_general)]
        
        dunnett_test = Dunnett(input, "base", "target", "names", "variant")
        z_test = Ztest(input, "base", "target", "names", "variant")

        dunnett_p_value = dunnett_test.variant_pvalue(alternative="two-sided")
        z_p_value = z_test.variant_pvalue(alternative="two-sided")

        if dunnett_p_value <= alpha:
            dunnett_positives += 1
        if z_p_value <= alpha:
            z_positives += 1

    print(f'FPR for sample size {size}')
    
    l, r = proportion_confint(count=dunnett_positives, nobs=n_iterations, alpha=0.10, method='wilson')
    print(f'Dunnet: {dunnett_positives / n_iterations:.3f} ± {(r - l) / 2:.3f}')

    l, r = proportion_confint(count=z_positives, nobs=n_iterations, alpha=0.10, method='wilson')
    print(f'Z-test: {z_positives / n_iterations:.3f} ± {(r - l) / 2:.3f}')

    print()
    
```

</details>

    FPR for sample size 100
    Dunnet: 0.048 ± 0.011
    Z-test: 0.048 ± 0.011

    FPR for sample size 1000
    Dunnet: 0.050 ± 0.011
    Z-test: 0.050 ± 0.011

    FPR for sample size 10000
    Dunnet: 0.051 ± 0.011
    Z-test: 0.051 ± 0.011

Отлично! Похоже, 0.05 каждый раз попадает в 90% доверительный интервал для FPR, а значит, критерий корректен. Более того, числа в точности совпадают — как и ожидалось. Теперь проверим ещё и мощность.

### Мощность в A/B

<details>
<summary>Код</summary>

``` python
np.random.seed(2024)

alpha = 0.05
n_iterations = 1000
p_general = 0.10
effect_size = 0.2

input = dict.fromkeys(["base", "target", "names", "variant"])
input["names"] = ["A", "B"]
input["variant"] = "B"

for size in map(int, [1e2, 1e3, 1e4]):

    dunnett_positives = 0
    z_positives = 0

    for i in range(n_iterations):

        input["base"] = [size, size]
        input["target"] = [generate_sample(size, p_general), generate_sample(size, p_general * (1 + effect_size))]
        
        dunnett_test = Dunnett(input, "base", "target", "names", "variant")
        z_test = Ztest(input, "base", "target", "names", "variant")

        dunnett_p_value = dunnett_test.variant_pvalue(alternative="two-sided")
        z_p_value = z_test.variant_pvalue(alternative="two-sided")

        if dunnett_p_value <= alpha:
            dunnett_positives += 1
        if z_p_value <= alpha:
            z_positives += 1

    print(f'TPR of {effect_size:.0%} effect size for sample size {size}')
    
    l, r = proportion_confint(count=dunnett_positives, nobs=n_iterations, alpha=0.10, method='wilson')
    print(f'Dunnet: {dunnett_positives / n_iterations:.3f} ± {(r - l) / 2:.3f}')

    l, r = proportion_confint(count=z_positives, nobs=n_iterations, alpha=0.10, method='wilson')
    print(f'Z-test: {z_positives / n_iterations:.3f} ± {(r - l) / 2:.3f}')

    print()
    
```

</details>

    TPR of 20% effect size for sample size 100
    Dunnet: 0.085 ± 0.015
    Z-test: 0.085 ± 0.015

    TPR of 20% effect size for sample size 1000
    Dunnet: 0.306 ± 0.024
    Z-test: 0.306 ± 0.024

    TPR of 20% effect size for sample size 10000
    Dunnet: 0.992 ± 0.005
    Z-test: 0.992 ± 0.005

Мы на верном пути — числа в точности совпадают, а значит, в случае двух групп тест Даннетта как минимум не уступает по мощности стандартной процедуре. Пора испытать его так, как его и задумывали использовать: встречайте многовариантное тестирование!

## Многовариантный ABC-тест

### Монте-Карло

Теперь будем следить за тем, как критерий контролирует не отдельный FPR, а групповую вероятность ошибки (family-wise error rate, FWER). Кроме того, чтобы продолжить сравнение с классическим Z-тестом, к последнему нужно применить поправку Бонферрони, иначе он не будет корректно контролировать FWER.

<details>
<summary>Код</summary>

``` python
def fwe(x: np.ndarray, alpha: float) -> bool:
    """
    Indicates either at least one of null hypotheses is rejected
    """
    return max(x <= alpha)

def bonferroni_fwe(x: np.ndarray, alpha: float, n: int) -> bool:
    """
    Bonferroni correction for FWER, you can think of as it's Bonferroni-Holm procedure
    Because to have a False Positive result it's necessary and sufficient that at least one of `n` p-values doesn't exceed `alpha` / `n`
    """
    return fwe(x, alpha / n)
```

</details>

Чтобы упростить дальнейший код, процедура Монте-Карло обёрнута в функцию, которая принимает все нужные параметры как аргументы.

<details>
<summary>Код</summary>

``` python
def monte_carlo(
    aa_test: bool = True,
    verbose: bool = True,
    n_iterations: int = 1000,
    group_size: int = 100,
    n_groups: int = 3,
    p_general: float = 0.1,
    effect_size: float = 0.2,
    alpha: float = 0.05,
) -> dict:

    input = dict.fromkeys(["base", "target", "names", "variant"])
    input["names"] = [chr(ord("A") + i) for i in range(n_groups)]
    input["variant"] = input["names"][-1]

    dunnett_positives = 0
    z_positives = 0

    for i in range(n_iterations):

        input["base"] = [group_size] * n_groups
        input["target"] = [generate_sample(group_size, p_general) for _ in range(n_groups - 1)]
        input["target"] += [generate_sample(group_size, p_general * (1 + effect_size * (1 - aa_test)))]

        dunnett_test = Dunnett(input, "base", "target", "names", "variant")
        z_test = Ztest(input, "base", "target", "names", "variant")

        dunnett_p_value = dunnett_test.groups_results(alternative="two-sided")["p-value"]
        z_p_value = z_test.groups_results(alternative="two-sided")["p-value"]

        if aa_test:
            if fwe(dunnett_p_value, alpha):
                dunnett_positives += 1
            if bonferroni_fwe(z_p_value, alpha, 2):
                z_positives += 1
        else:
            if isinstance(dunnett_p_value, np.ndarray) and dunnett_p_value[-1] <= alpha:
                dunnett_positives += 1
            elif isinstance(dunnett_p_value, np.float64) and dunnett_p_value <= alpha:
                dunnett_positives += 1
            if sidak_holm(z_p_value, alpha)[-1]:
                z_positives += 1
            
    dl, dr = proportion_confint(count=dunnett_positives, nobs=n_iterations, alpha=0.10, method='wilson')
    zl, zr = proportion_confint(count=z_positives, nobs=n_iterations, alpha=0.10, method='wilson')

    if verbose:
        print (
            f"{'FPR' if aa_test else f'TPR of {effect_size:.0%} effect size'} for sample size {group_size}\n"
            f" - Dunnett: {dunnett_positives / n_iterations:.3f} ± {(dr - dl) / 2:.3f}\n"
            f" - Z-Test: {z_positives / n_iterations:.3f} ± {(zr - zl) / 2:.3f}\n"
        )
    return {"dunnett": [dl, dunnett_positives / n_iterations, dr], "z-test": [zl, z_positives / n_iterations, zr]}
```

</details>

### Корректность

Сначала корректность: проверим, умеют ли методы контролировать FWER на заданном уровне $\alpha$.

<details>
<summary>Код</summary>

``` python
np.random.seed(2024)

for size in [1e2, 5e2, 1e3, 5e3]:
    _ = monte_carlo(aa_test=True, group_size=int(size))
```

</details>

    FPR for sample size 100
     - Dunnett: 0.045 ± 0.011
     - Z-Test: 0.042 ± 0.010

    FPR for sample size 500
     - Dunnett: 0.048 ± 0.011
     - Z-Test: 0.045 ± 0.011

    FPR for sample size 1000
     - Dunnett: 0.063 ± 0.013
     - Z-Test: 0.056 ± 0.012

    FPR for sample size 5000
     - Dunnett: 0.050 ± 0.011
     - Z-Test: 0.046 ± 0.011

Супер: оба метода корректно контролируют FWER — и тест Даннетта без всяких поправок, и Z-тест с поправкой Бонферрони — Холма.

### Мощность

Теперь пора задать полноценную нисходящую (step-down) процедуру для многовариантного тестирования. Её упрощённая версия хорошо подходит для оценки FWER, но для анализа мощности уже не годится.
Я предпочитаю процедуру Шидака — Холма, поскольку она известна как самая мощная процедура, контролирующая FWER, хотя с ростом размера выборки разница с Бонферрони — Холмом почти незаметна.

<details>
<summary>Код</summary>

``` python
def sidak_holm(p_values: np.ndarray, alpha: float) -> np.ndarray:
    """
    Step down Sidak-Holm procedure
    If the statistics are jointly independent, no procedure can be constructed to control FWER that is more powerful than the Sidak-Holm method
    """
    m = p_values.size
    adjusted_alpha = np.array([1 - (1 - alpha) ** (1 / (m - i + 1)) for i in range(1, m + 1)])
    sorted_indexes = np.argsort(p_values)
    sorted_pvalues = p_values[sorted_indexes]
    first_reject = (list(sorted_pvalues <= adjusted_alpha) + [False]).index(False)
    result = np.array([True] * first_reject + [False] * (m - first_reject))
    return result[np.argsort(sorted_indexes)]
```

</details>

Для проверки мощности предлагаю взять две тестовые группы и одну контрольную, причём в одну из тестовых групп добавим эффект — прирост в 20%. Тогда нулевая гипотеза должна отвергаться, и мы измеряем долю истинно положительных результатов (True Positive Rate) — долю отвергнутых гипотез среди всех итераций.

<details>
<summary>Код</summary>

``` python
np.random.seed(2024)

for size in [1e2, 5e2, 1e3, 5e3]:
    _ = monte_carlo(aa_test=False, group_size=int(size))
```

</details>

    TPR of 20% effect size for sample size 100
     - Dunnett: 0.051 ± 0.011
     - Z-Test: 0.043 ± 0.011

    TPR of 20% effect size for sample size 500
     - Dunnett: 0.104 ± 0.016
     - Z-Test: 0.092 ± 0.015

    TPR of 20% effect size for sample size 1000
     - Dunnett: 0.265 ± 0.023
     - Z-Test: 0.240 ± 0.022

    TPR of 20% effect size for sample size 5000
     - Dunnett: 0.855 ± 0.018
     - Z-Test: 0.842 ± 0.019

Результаты обнадёживают! Мощность теста Даннетта каждый раз выше мощности Z-теста с процедурой Шидака — Холма.
Правда, разница незначима, так что нельзя с уверенностью сказать, что он лучше. Поэкспериментируем ещё с параметрами и поменяем `effect_size`

<details>
<summary>Код</summary>

``` python
np.random.seed(2024)

for effect_size in [0.1, 0.2, 0.3]:
    _ = monte_carlo(aa_test=False, group_size=3000, effect_size=effect_size)
```

</details>

    TPR of 10% effect size for sample size 3000
     - Dunnett: 0.163 ± 0.019
     - Z-Test: 0.157 ± 0.019

    TPR of 20% effect size for sample size 3000
     - Dunnett: 0.589 ± 0.026
     - Z-Test: 0.569 ± 0.026

    TPR of 30% effect size for sample size 3000
     - Dunnett: 0.927 ± 0.014
     - Z-Test: 0.914 ± 0.015

Здорово, результат не меняется. И если мы знаем, что Шидак — Холм — самый мощный метод контроля FWER в общем случае, то теперь видим, что Даннетт как минимум не хуже. Наконец, самая интересная переменная — число тестовых групп, давайте поварьируем и её.

<details>
<summary>Код</summary>

``` python
np.random.seed(2024)

for n_groups in [3, 5, 7]:
    _ = monte_carlo(aa_test=False, group_size=3000, n_groups=n_groups)
```

</details>

    TPR of 20% effect size for sample size 3000
     - Dunnett: 0.608 ± 0.025
     - Z-Test: 0.601 ± 0.025

    TPR of 20% effect size for sample size 3000
     - Dunnett: 0.544 ± 0.026
     - Z-Test: 0.506 ± 0.026

    TPR of 20% effect size for sample size 3000
     - Dunnett: 0.464 ± 0.026
     - Z-Test: 0.424 ± 0.026

Вот оно! Именно число групп влияет на итог. Чем больше групп в эксперименте, тем сильнее поправка Даннетта выигрывает по мощности у Шидака — Холма.
Так что построим заглавную картинку для этой статьи, которая показывает, как с ростом числа тестовых групп тест Даннетта обходит известную нисходящую процедуру.

<details>
<summary>Код</summary>

``` python
from tqdm.notebook import tqdm

np.random.seed(2024)
ztest_values = []
dunnett_values = []

for n_groups in tqdm(range(2, 16)):
    result = monte_carlo(aa_test=False, verbose=False, group_size=3000, n_groups=n_groups)
    dunnett_values.append(result["dunnett"])
    ztest_values.append(result["z-test"])
```

</details>

Для интерактивной визуализации используется Plotly — наведите курсор на график, чтобы увидеть детали.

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

def add_chart(figure, data, title):

    x = list(range(1, 15))
    color = next(palette)
    
    figure.add_trace(
        go.Scatter(
            name=title,
            x=x,
            y=[v[1] for v in data],
            mode='lines',
            line=dict(color=color),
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

add_chart(figure, dunnett_values, "Dunnnett's Correction")
add_chart(figure, ztest_values, 'Z-Test with Sidak-Holm')

figure.update_xaxes(
    title_text="Number of Treatment Groups"
)

figure.update_layout(
    yaxis_title='True Positive Rate',
    title={
        "x": 0.5,
        "text": 'Power of Сriterion',
    },
    hovermode="x",
    template="plotly_dark",
)

figure.show()
```

</details>

{{< plotly obj=multivariate-power >}}

## Заключение

Мы показали, что когда дизайн эксперимента удовлетворяет условиям применимости теста Даннетта (только $n$ сравнений $n$ тестовых групп с одной контрольной), то, по крайней мере для метрик-конверсий, поправка Даннетта мощнее стандартных нисходящих процедур вроде Шидака — Холма.

Хотя поправка Даннетта — однозначный победитель, это не значит, что наша команда отныне отказывается от Шидака — Холма. Правильный дизайн такой: сначала для многовариантного теста применяем поправку Даннетта, а поверх неё — процедуру Шидака — Холма, если между группами нужно сравнить несколько метрик, что бывает часто.

## Дополнительные материалы

1.  [Оригинальная статья в Journal of the American Statistical Association](https://amstat.tandfonline.com/doi/abs/10.1080/01621459.1955.10501294?journalCode=uasa20)
2.  [Многовариантное тестирование: лучшие практики](https://blog.analytics-toolkit.com/2017/multivariate-testing-practices-tools-mvt-abn-tests/)
3.  [Поправка Даннетта в Analytics Toolkit](https://www.analytics-toolkit.com/glossary/dunnett%E2%80%99s-correction/)
4.  [Проблема множественных сравнений](https://en.wikipedia.org/wiki/Multiple_comparisons_problem)
