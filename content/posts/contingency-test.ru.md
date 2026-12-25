---
title: "Тесты однородности: разбираемся до конца"
summary: "Почему точный тест Фишера — пережиток прошлого, а хи-квадрат — всё, что нужно"
author: "Никита Подложный"
date: "2024-12-01"
format:
    hugo-md:
        output-file: "contingency-test.md"
        html-math-method: katex
        code-fold: true
jupyter: python3
execute:
    enabled: false
---

## Обзор тестов для таблиц сопряжённости

**Введение**

В статистическом анализе тесты для таблиц сопряжённости играют ключевую роль, когда нужно изучить связь между двумя категориальными переменными. Это базовый инструмент для исследователей из самых разных областей: он позволяет понять, есть ли значимая связь между интересующими нас переменными.

**Зачем это на практике**

Чтобы показать практическую пользу таких тестов, возьмём реальный сценарий:
представим, что команда маркетинговых исследований изучает связь между удовлетворённостью клиентов (несколько уровней, например «Доволен», «Нейтрально», «Недоволен») и типом купленного товара (товаров несколько) на онлайн-маркетплейсе. Команда собирает данные по ограниченной выборке клиентов, которые недавно сделали покупку, и строит таблицу сопряжённости. Применив тест — например, точный тест Фишера или хи-квадрат, — исследователи могут определить, связаны ли удовлетворённость клиентов и тип купленного товара.

**О чём эта статья**

В этом ноутбуке мы разберём тонкости применения точного теста Фишера и теста хи-квадрат, нюансы реализации теста Фишера и его производительность. Мы сравним две реализации точного теста Фишера: одну на чистом Python, другую — через статистический пакет R с помощью библиотеки `rpy2`. Кроме того, мы внимательно посмотрим на скорость и точность обоих подходов, сравним их результаты и разберём преимущества каждого.

## Предыстория: точный тест Фишера и хи-квадрат

**Таблицы сопряжённости и статистическая независимость**

Таблицы сопряжённости лежат в основе этих тестов: в них записаны наблюдаемые частоты разных комбинаций категорий для двух или более переменных. Анализируя распределение частот в таблице, тесты помогают оценить, объясняются ли наблюдаемые закономерности случайностью или отражают реальную связь между переменными.

<details>
<summary>Код</summary>

``` python
table = [[1, 24, 5], [5, 20, 7], [14, 11, 7], [11, 14, 8], [10, 10, 10], [12, 12, 12]]
```

</details>

### Точный тест Фишера

Точный тест Фишера — непараметрический статистический тест, один из главных инструментов проверки гипотез для категориальных данных. Особенно он ценен на маленьких выборках, где нарушаются предпосылки теста хи-квадрат.

**Откуда берётся гипергеометрическое распределение**

Гипергеометрическое распределение возникает при выборке без возвращения из конечной генеральной совокупности, в которой есть объекты двух типов: «успехи» и «неудачи». В контексте таблиц сопряжённости эти объекты соответствуют разным категориям двух анализируемых переменных.

Рассмотрим генеральную совокупность размера N, в которой K объектов относятся к «успехам», а N-K — к «неудачам». Извлечём из неё без возвращения выборку размера n. Гипергеометрическое распределение описывает вероятность получить в выборке ровно k успехов.

**Формула гипергеометрического распределения**

Функция вероятности гипергеометрического распределения имеет вид:

$$P(X=k) = \frac{\binom{K}{k} \binom{N-K}{n-k}}{\binom{N}{n}}$$

где:

-   N: размер генеральной совокупности
-   K: число успехов в генеральной совокупности
-   n: размер выборки
-   k: число успехов в выборке

**Точный тест Фишера: применяем гипергеометрическое распределение**

Точный тест Фишера с помощью гипергеометрического распределения вычисляет точную вероятность получить данную таблицу сопряжённости или ещё более экстремальную при нулевой гипотезе о независимости переменных. Затем по этой точной вероятности оценивается статистическая значимость наблюдаемой связи.

### Хи-квадрат

Тест хи-квадрат — ещё один широко используемый метод анализа таблиц сопряжённости, который позволяет определить, есть ли значимая связь между категориальными переменными. Он опирается на распределение хи-квадрат.

**Статистика хи-квадрат: измеряем расхождение**

Тест хи-квадрат вычисляет статистику $\chi^2$, которая количественно описывает расхождение между наблюдаемыми частотами в таблице сопряжённости и частотами, ожидаемыми при нулевой гипотезе о независимости. Нулевая гипотеза предполагает, что связи между переменными нет, а значит, наблюдаемые частоты должны быть близки к ожидаемым.

**Проверка нулевой гипотезы**

Затем рассчитанную статистику сравнивают с распределением хи-квадрат, число степеней свободы которого определяется размерами таблицы сопряжённости. Если таблица имеет размер $N \times M$, то число степеней свободы равно $(N-1)(M-1)$

**Предпосылки и ограничения**

Обе процедуры, как и любой статистический тест, работают при определённых предпосылках, от которых зависит корректность результатов.
Их общие требования:

1.  **Категориальные данные:** анализируемые переменные должны быть категориальными, то есть делиться на отдельные категории или группы.
2.  **Независимые наблюдения:** наблюдения в таблице сопряжённости должны быть независимы друг от друга. Это значит, что исход одного наблюдения не должен влиять на исход другого.

Кроме того, у каждого из тестов есть третье, дополнительное требование

-   Фишер: **фиксированные маргинальные суммы**

> Суммы по строкам и столбцам таблицы сопряжённости считаются фиксированными. Это означает, что размеры выборок для каждой категории заданы заранее.

-   Хи-квадрат: **размеры выборок**

> Ожидаемые частоты в ячейках должны быть достаточно большими, чтобы аппроксимация хи-квадрат была корректной

Судя по всему, именно третье условие в обоих случаях — самое сложное.

Третья предпосылка теста Фишера довольно строгая и на практике обычно не выполняется. В семействе точных тестов есть и другие представители, свободные от этого требования, например тесты Бошлу (Boschloo) или Барнарда (Barnard), но они гораздо затратнее по вычислениям: им нужно оценивать мешающие параметры (nuisance parameters), и реализовать их для таблиц больше 2x2 на практике невозможно. Так что производительность — главная проблема точных тестов, и если она встаёт, то вместо них рекомендуют применять тест хи-квадрат.

Для хи-квадрат нарушение третьей предпосылки может привести к неточным результатам. В таких случаях часто предпочитают точный тест Фишера, потому что он справляется с маленькими выборками и разреженными таблицами, где аппроксимации теста хи-квадрат могут не работать.

## Реализация точного теста Фишера

### Тест Фишера NxM на Python

Поскольку популярные статистические пакеты Python, такие как `scipy` или `statsmodels`, не предоставляют точный тест Фишера для таблиц больше 2x2, вот моя реализация этой процедуры на чистом Python; подробности — в документации к функции ниже.

<details>
<summary>Код</summary>

``` python
import math


def _pvalue(func: object, shape: tuple=(2,2)) -> str:
    print(f"p-value: {func([row[:shape[1]] for row in table[:shape[0]]]):.5f}")


def NxM_Fisher_exact_test(table: list[list]) -> float:
    """
    Performs Fisher's exact test for a contingency table of an arbitrary size.

    Parameters
    ----------
    table: list[list]
        contingency matrix M x N

    Returns
    -------
    p-value: float
    """
    num_rows = len(table)
    num_cols = len(table[0])

    row_sums = [sum(row) for row in table]
    col_sums = [sum(table[i][j] for i in range(num_rows)) for j in range(num_cols)]

    log_p_constant = (
        sum(math.lgamma(x + 1) for x in row_sums)
        + sum(math.lgamma(y + 1) for y in col_sums)
        - math.lgamma(sum(row_sums) + 1)
    )

    def calculate_log_probability(matrix):
        """
        Calculates the log-probability of a contingency table n x m.

        Fisher's statistic under the truthful null hypothesis has a
        hypergeometric distribution of the numbers in the cells of the table.

        Therefore the probability of the contingency table follows
        hypergeometric probability mass function $C^K_k * C^N-K_n-k / C^N_n$

        So, simplifying it's clear that the probability follows:
        the product of factorials of total row and total columns counts
        divided by the total count factorial and factorials of each cell count.

        row_1! x..x row_n! x col_1! x..x col_m! / (cell_11! x..x cell_nm! x total!)

        1. As the gamma function satisfies: gamma(n + 1) = n!
        and it's computationally more stable- it's used instead of factorials.

        2. Making the computations more stable I'm switching from product to sum
        using logarithmic probability.

        """
        return log_p_constant - sum(
                math.lgamma(cell + 1) for row in matrix for cell in row
        )

    log_p_obs = calculate_log_probability(table)

    p_value = 0

    def dfs(matrix: list[list], row_id, col_id, tol=1e-10):
        """
        Recursive depth-first search function

        Generates all possible contingency tables and calculates their
        log-probability adding up those, that are at least as extreme as
        the observed contingency table, to the total p-value

        Args:
            matrix: A list of lists representing the contingency table
            row_id: Row index up to which the table is already filled
            col_id: Column index up to which the table is already filled
            tol: Maximum absolute log-probability comparison error

        Returns:
            None
        """
        nonlocal p_value

        # Copy is necessary to make recursion working
        table = [row.copy() for row in matrix]

        # Stopping condition - only the last row and column are left
        if row_id == num_rows - 1 and col_id == num_cols - 1:

            for i in range(row_id): # fill last column
                table[i][col_id] = row_sums[i] - sum(table[i][:col_id])
            for j in range(col_id): # fill last row
                table[row_id][j] = col_sums[j] - sum(table[i][j] for i in range(row_id))

            bottom_right_cell = row_sums[row_id] - sum(table[row_id][:col_id])

            if bottom_right_cell < 0:
                # Non-reliable table, all cells must be non-negative
                return

            else:
                table[row_id][col_id] = bottom_right_cell
                log_p = calculate_log_probability(table)

                if log_p <= log_p_obs + tol:
                    p_value += math.exp(log_p)

                return

        # Fill the table until the Stopping condition isn't met
        else:

            remaining_row_sum = row_sums[row_id] - sum(table[row_id])
            remaining_col_sum = col_sums[col_id] - sum(table[i][col_id] for i in range(num_rows))

            for k in range(min(remaining_row_sum, remaining_col_sum) + 1):

                table[row_id][col_id] = k

                if row_id == num_rows - 2 and col_id == num_cols - 2:
                    dfs(table, row_id + 1, col_id + 1, tol=tol)
                elif row_id == num_rows - 2:
                    dfs(table, 0, col_id + 1, tol=tol)
                else:
                    dfs(table, row_id + 1, col_id, tol=tol)

    dfs(matrix=[[0] * num_cols for _ in range(num_rows)], row_id=0, col_id=0)

    return p_value
```

</details>

Хотя этот точный тест даёт точный ответ, у него есть ограничения, связанные с вычислительной сложностью, особенно на больших таблицах сопряжённости. С ростом размера таблицы число возможных вариантов расположения данных растёт экспоненциально, и вычисления занимают всё больше времени.

``` python
_pvalue(NxM_Fisher_exact_test, shape=(3, 2))
```

    p-value: 0.00014

### Тест Фишера NxM на R

Другой вариант — воспользоваться мостом `rpy` из Python в R: эта функция работает с таблицами сопряжённости произвольного размера, и, к сожалению, аналогов в Python у неё нет.

<details>
<summary>Код</summary>

``` python
import numpy as np

import rpy2.robjects.numpy2ri
from rpy2.robjects.packages import importr


def R_fisher_exact_test(table: list[list]) -> float:
    """
    Performs exact Fisher's test using R

    Parameters
    ----------
    table: list[list]
        contingency matrix M x N

    Returns
    -------
    p-value: float
    """

    # Enable automatic conversion between NumPy and R arrays
    rpy2.robjects.numpy2ri.activate()

    # Import necessary R package
    stats = importr('stats')

    # Perform Fisher's test using the R function with more memory to get p-value
    result = stats.fisher_test(np.array(table), workspace = 2e9)

    # Extract the p-value
    p_value = result[0][0]

    return p_value
```

</details>

Обратите внимание, что у пакета `rpy2` есть нативные зависимости: в частности, нужен установленный R вместе с соответствующими библиотеками.

``` python
_pvalue(R_fisher_exact_test, shape=(3, 2))
```

    p-value: 0.00014

### Различия в алгоритмах: Python и R

Обе реализации, на Python и на R, в итоге считают p-value точного теста Фишера, но под капотом у них разные алгоритмы, и у каждого свои сильные и слабые стороны. Понимать эти различия важно, чтобы выбрать подходящую реализацию под конкретную задачу.

**Python:** рекурсивный алгоритм перебирает все возможные таблицы сопряжённости, которые могут возникнуть при нулевой гипотезе. Подход концептуально простой, но может стать вычислительно дорогим.

**R:** напротив, использует оптимизированные алгоритмы и структуры данных, специально созданные для эффективного расчёта точного теста Фишера. Эти алгоритмы, часто написанные на компилируемых языках, применяют продвинутые численные методы и представления данных, чтобы свести вычислительные издержки к минимуму.

### Сравнение производительности

**Компромиссы и соображения:**

Выбор между реализациями на Python и R зависит от конкретных задач анализа. Для небольших таблиц может хватить реализации на Python — её легко понять и написать. Но с ростом размера таблицы вычислительные преимущества реализации на R становятся всё заметнее.

Предлагаю сгенерировать случайные таблицы сопряжённости размером от 2x2 до 5x5 — это покрывает широкий спектр сценариев, которые встречаются на практике. Для каждого размера таблицы измерим время, которое нужно реализациям на Python и R, чтобы посчитать p-value.

<details>
<summary>Код</summary>

``` python
%%time
_pvalue(NxM_Fisher_exact_test, shape=(3, 2))
_pvalue(NxM_Fisher_exact_test, shape=(4, 2))
_pvalue(NxM_Fisher_exact_test, shape=(3, 3))
```

</details>

    p-value: 0.00014
    p-value: 0.00012
    p-value: 0.00085
    CPU times: user 745 ms, sys: 7.96 ms, total: 753 ms
    Wall time: 756 ms

<details>
<summary>Код</summary>

``` python
%%time
_pvalue(R_fisher_exact_test, shape=(3, 2))
_pvalue(R_fisher_exact_test, shape=(4, 2))
_pvalue(R_fisher_exact_test, shape=(3, 3))
```

</details>

    p-value: 0.00014
    p-value: 0.00012
    p-value: 0.00085
    CPU times: user 2.6 s, sys: 219 ms, total: 2.82 s
    Wall time: 2.82 s

<details>
<summary>Код</summary>

``` python
%%time
_pvalue(R_fisher_exact_test, shape=(4, 3))
```

</details>

    p-value: 0.00149
    CPU times: user 1.46 s, sys: 97 ms, total: 1.55 s
    Wall time: 1.88 s

<details>
<summary>Код</summary>

``` python
%%time
_pvalue(NxM_Fisher_exact_test, shape=(4, 3))
```

</details>

    p-value: 0.00149
    CPU times: user 8min, sys: 921 ms, total: 8min 1s
    Wall time: 8min 5s

На таблицах больше 2 x 5 и 3 x 3 функция из пакета R может заметно обгонять аналог на Python, тогда как на таблицах поменьше блистает функция на чистом Python.

Бенчмарки показали явную тенденцию: на больших таблицах реализация на Python проигрывает по времени выполнения. С ростом размеров таблицы разрыв в производительности между двумя реализациями резко увеличивается. Это согласуется с алгоритмическими различиями, о которых шла речь выше: оптимизированные алгоритмы и структуры данных реализации на R оказались эффективнее.

В качестве эмпирического правила предлагаю применять R, если $N \times M > 10$, а в остальных случаях предпочтительнее Python, к тому же у него нет никаких зависимостей от ненативных пакетов

### Сравнение точности

Помимо производительности, убедимся, что p-value, которые дают оба метода, совпадают

<details>
<summary>Код</summary>

``` python
from scipy.stats import multinomial

from statsmodels.stats.proportion import proportion_confint

P = np.arange(.1, .35, .05)
n = 40

rv = multinomial(n, P)

np.random.seed(2024)

tol = 1e-5
alpha = 0.05
n_iterations = 100


for shape in [(2, 2), (2, 4), (3, 3)]:

    false_positives = 0

    for i in range(n_iterations):

        contingency_table = rv.rvs(shape[0])

        p_value_py = NxM_Fisher_exact_test([row[:shape[1]] for row in contingency_table])
        p_value_r = R_fisher_exact_test([row[:shape[1]] for row in contingency_table])

        if abs(p_value_py - p_value_r) > tol:
            print(f"Different p-values! Python: {p_value_py}, R: {p_value_r}")
            break
        elif p_value_py <= alpha:
            false_positives += 1

    l, r = proportion_confint(count=false_positives, nobs=n_iterations, alpha=0.10, method='wilson')
    print(f"shape: {shape}, false positives: {false_positives/n_iterations:.3f} ± {(r - l) / 2:.3f}")
```

</details>

    shape: (2, 2), false positives: 0.020 ± 0.026
    shape: (2, 4), false positives: 0.030 ± 0.030
    shape: (3, 3), false positives: 0.030 ± 0.030

Итак, по множеству итераций для разных таблиц и размеров видно, что нет ни одного случая расхождения p-value, так что эквивалентность на практике очевидна. Кроме того, я проверил уровень ошибки I рода: он заметно ниже границы в 5%, а значит, по своей сути критерии корректны.

### Анализ качества: сравнительный бенчмарк

Как пишут в учебниках, точный тест Фишера особенно хорош, когда выборки маленькие или таблицы сопряжённости разреженные. Он даёт точные p-value даже тогда, когда предпосылки других популярных тестов, например хи-квадрат, могут нарушаться. Благодаря этому точный тест Фишера незаменим при работе с ограниченными данными или в ситуациях, где аппроксимация хи-квадрат неприменима.

Предлагаю процедуру, которая позволяет проверить эти утверждения, а именно — испытать мощность точного теста, когда предпосылки хи-квадрат не выполнены. Сначала проверим корректность обоих методов, а затем их мощность.

<details>
<summary>Код</summary>

``` python
def chi_squared_challenge(
    shape: tuple = (2, 2),
    n_iterations: int=1_000,
    alpha: float=0.05,
    aa_test: bool=True
) -> None:

    for i in range(1 + len(rv.rvs()[0]) - shape[1]):

        fisher_positives = 0
        chi2_positives = 0
        chi2_yates_positives = 0

        zero_expected_count = 0

        less_than_5 = 0
        less_than_10 = 0

        for _ in range(n_iterations):

            contingency_table = rv.rvs(shape[0])[:, i:i+shape[1]]

            if not aa_test:
                contingency_table[0] = contingency_table[0] ** 2

            if np.min(contingency_table) == 0:
                zero_expected_count += 1
                continue

            less_than_5 += np.max(np.array(contingency_table) < 5)
            less_than_10 += np.max(np.array(contingency_table) < 10)

            if shape == (2, 2):
                p_value_fisher = fisher_exact(contingency_table).pvalue
                p_value_chi2_yates = chi2_contingency(contingency_table, correction=True).pvalue
                if p_value_chi2_yates <= alpha:
                    chi2_yates_positives += 1
            else:
                p_value_fisher = NxM_Fisher_exact_test(contingency_table)
            p_value_chi2 = chi2_contingency(contingency_table, correction=False).pvalue


            if p_value_chi2 <= alpha:
                chi2_positives += 1
            if p_value_fisher <= alpha:
                fisher_positives += 1

        valid_tables = n_iterations - zero_expected_count

        print(
            f"\nIf out of {valid_tables} valid {shape[0]}x{shape[1]} tables "
            f"(w/o zero expected count) number of tables with less than:"
            f"\n - 5 elements in any cell is {less_than_5}"
            f"\n - 10 elements in any cell is {less_than_10}"
            f"\n Then p-values are:"
        )

        l, r = proportion_confint(count=fisher_positives, nobs=valid_tables, alpha=0.10, method='wilson')
        print(f"Fisher positives: {fisher_positives/valid_tables:.3f} ± {(r - l) / 2:.3f}")

        l, r = proportion_confint(count=chi2_positives, nobs=valid_tables, alpha=0.10, method='wilson')
        print(f"Chi2 positives: {chi2_positives/valid_tables:.3f} ± {(r - l) / 2:.3f}")

        if not shape == (2, 2):
            continue

        l, r = proportion_confint(count=chi2_yates_positives, nobs=valid_tables, alpha=0.10, method='wilson')
        print(f"Chi2 Yates positives: {chi2_yates_positives/valid_tables:.3f} ± {(r - l) / 2:.3f}")
```

</details>

Среди требований к ожидаемым частотам в ячейках, которые часто встречаются в литературе для применения теста хи-квадрат, распространено такое правило: не меньше 5 (иногда требуют 10) во всех ячейках таблицы 2x2 и 5 или больше в 80% ячеек для таблиц большего размера, но без ячеек с нулевой ожидаемой частотой. Кроме того, если для таблицы 2x2 условие не выполняется, применяют поправку Йейтса.

Сначала проверим, насколько оправданы эти условия для таблиц 2x2.

#### Корректность

<details>
<summary>Код</summary>

``` python
np.random.seed(26)

chi_squared_challenge(aa_test=True)
```

</details>


    If out of 969 valid 2x2 tables (w/o zero expected count) number of tables with less than:
     - 5 elements in any cell is 915
     - 10 elements in any cell is 969
     Then p-values are:
    Fisher positives: 0.019 ± 0.007
    Chi2 positives: 0.043 ± 0.011
    Chi2 Yates positives: 0.011 ± 0.006

    If out of 993 valid 2x2 tables (w/o zero expected count) number of tables with less than:
     - 5 elements in any cell is 566
     - 10 elements in any cell is 993
     Then p-values are:
    Fisher positives: 0.024 ± 0.008
    Chi2 positives: 0.050 ± 0.011
    Chi2 Yates positives: 0.015 ± 0.006

    If out of 1000 valid 2x2 tables (w/o zero expected count) number of tables with less than:
     - 5 elements in any cell is 178
     - 10 elements in any cell is 993
     Then p-values are:
    Fisher positives: 0.032 ± 0.009
    Chi2 positives: 0.052 ± 0.012
    Chi2 Yates positives: 0.022 ± 0.008

    If out of 1000 valid 2x2 tables (w/o zero expected count) number of tables with less than:
     - 5 elements in any cell is 27
     - 10 elements in any cell is 831
     Then p-values are:
    Fisher positives: 0.033 ± 0.009
    Chi2 positives: 0.049 ± 0.011
    Chi2 Yates positives: 0.022 ± 0.008

#### Мощность

<details>
<summary>Код</summary>

``` python
np.random.seed(26)

chi_squared_challenge(aa_test=False)
```

</details>


    If out of 969 valid 2x2 tables (w/o zero expected count) number of tables with less than:
     - 5 elements in any cell is 785
     - 10 elements in any cell is 969
     Then p-values are:
    Fisher positives: 0.300 ± 0.024
    Chi2 positives: 0.359 ± 0.025
    Chi2 Yates positives: 0.265 ± 0.023

    If out of 993 valid 2x2 tables (w/o zero expected count) number of tables with less than:
     - 5 elements in any cell is 373
     - 10 elements in any cell is 987
     Then p-values are:
    Fisher positives: 0.325 ± 0.024
    Chi2 positives: 0.370 ± 0.025
    Chi2 Yates positives: 0.295 ± 0.024

    If out of 1000 valid 2x2 tables (w/o zero expected count) number of tables with less than:
     - 5 elements in any cell is 90
     - 10 elements in any cell is 897
     Then p-values are:
    Fisher positives: 0.334 ± 0.025
    Chi2 positives: 0.363 ± 0.025
    Chi2 Yates positives: 0.305 ± 0.024

    If out of 1000 valid 2x2 tables (w/o zero expected count) number of tables with less than:
     - 5 elements in any cell is 9
     - 10 elements in any cell is 586
     Then p-values are:
    Fisher positives: 0.351 ± 0.025
    Chi2 positives: 0.387 ± 0.025
    Chi2 Yates positives: 0.327 ± 0.024

Сюрприз! Этот пример показывает, что ни поправка Йейтса, ни точный тест Фишера вообще не нужны! Тест хи-квадрат не завышает число ошибок I рода и сохраняет мощность как минимум на уровне точного теста, независимо от количества ячеек с низкими частотами.

К слову: вместо теста Фишера можно применять и другие точные тесты, например тест Бошлу даёт более высокую мощность, но он а) гораздо медленнее и б) всё равно хуже обычного хи-квадрат — можете убедиться в этом сами в качестве упражнения. Подсказка: в `scipy` есть функция `boschloo_exact`

Хорошо, с 2x2 всё ясно, а что, если таблица побольше?

<details>
<summary>Код</summary>

``` python
np.random.seed(26)

chi_squared_challenge(shape=(2, 4), aa_test=False)
```

</details>


    If out of 969 valid 2x4 tables (w/o zero expected count) number of tables with less than:
     - 5 elements in any cell is 804
     - 10 elements in any cell is 969
     Then p-values are:
    Fisher positives: 0.685 ± 0.025
    Chi2 positives: 0.688 ± 0.024

    If out of 993 valid 2x4 tables (w/o zero expected count) number of tables with less than:
     - 5 elements in any cell is 388
     - 10 elements in any cell is 993
     Then p-values are:
    Fisher positives: 0.666 ± 0.025
    Chi2 positives: 0.672 ± 0.024

Значения мощности статистически неразличимы, так что хи-квадрат по-прежнему выигрывает: он гораздо проще в вычислениях, а для заданной мной модели данных, похоже, справляется и с маленькими таблицами — низкие значения в ячейках он переваривает как минимум не хуже теста Фишера.

#### Как интерпретировать результаты симуляций Монте-Карло

Отдельно отмечу, что симуляции Монте-Карло дают ценное понимание того, как ведут себя статистические тесты, но интерпретировать их результаты нужно осторожно, помня об их ограничениях.

Симуляции могут имитировать реальные сценарии, но они по своей природе ограничены предпосылками и параметрами, заложенными при их построении. Они могут не отражать всей сложности реальных данных и не обобщаться на все ситуации. Поэтому при интерпретации результатов важно учитывать конкретный контекст и ограничения симуляции.

При этом должен признать, что я не ставлю целью доказать, что точные тесты не нужны ни в одном дизайне эксперимента. Скорее, я призываю вас проверить на прочность ваши данные и особенности ваших экспериментов: вполне возможно, вы обнаружите, что для таблиц сопряжённости вам хватает теста хи-квадрат.

### Когда точный тест Фишера всё же лучше хи-квадрат

Даже если тест хи-квадрат хорошо показывает себя в симуляциях Монте-Карло, есть веские теоретические и практические причины в отдельных ситуациях предпочесть точный тест Фишера. Понимать эти причины важно, чтобы осознанно выбирать тест.

1.  Разреженная таблица: тест хи-квадрат опирается на аппроксимации, которые могут не работать на разреженных таблицах сопряжённости.
2.  Размер выборки: тест хи-квадрат основан на асимптотическом распределении статистики, а оно предполагает, что выборка большая.
3.  Размер эффекта: хи-квадрат может быть менее чувствителен к маленьким эффектам, потому что аппроксимация может быть недостаточно точной.

Так что ещё раз: чтобы гарантировать, что в вашей модели данных точные тесты не нужны, нужно осознанно симулировать распределения ваших данных (особенно когда речь идёт о разреженных таблицах, маленьких выборках и маленьких эффектах), а уже потом принимать решение. Процесс, который я здесь показал, основан на данных, с которыми чаще всего работает моя команда, и, к счастью, их легко симулировать мультиномиальным распределением.

## Общий пайплайн

Напоследок предлагаю полный пайплайн того, как эффективно организовать тесты для таблиц сопряжённости: когда нужно применять точный тест Фишера, а когда достаточно хи-квадрат.

Как вы знаете, точные тесты могут считаться долго, и мне хочется контролировать время, которое я отвожу на выполнение функции.

Реализовать таймауты можно несколькими способами. Мой любимый — использовать возможности `multiprocessing`, однако в продакшене не всегда можно запустить подпроцесс из основного процесса, поэтому я покажу ещё один лаконичный способ задать таймаут — с помощью библиотеки `func_timeout`.

### Параллельное выполнение

Простой декоратор, который передаёт результат из подпроцесса в основной процесс.

<details>
<summary>Код</summary>

``` python
from typing import Optional
from functools import wraps
from multiprocessing import Queue, Process

def subprocess_output(procedure: object, queue: Optional[Queue]=None) -> object:

    @wraps(procedure)
    def wrapper(*args, **kwargs):

        p_value = procedure(*args, **kwargs)
        queue.put(p_value)

        return p_value

    return wrapper


def concurrent_test(
    method: object,
    table: list[list],
    name: str="NxM Fisher's exact test",
    timeout: int=10,
) -> float:
    """
    Runs the given method in a separate process with a timeout.
    If the process takes longer than the timeout, it is terminated.
    The result is returned from the main process.

    Parameters
    ----------
    method: object
        The method to be run in a separate process.
    table: list[list]
        Contingency matrix M x N
    name: str
        Process name
    timeout: int
        Time limit for subprocess execution

    Returns
    -------
    p-value: float
    """
    queue = Queue()
    procedure = subprocess_output(method, queue)
    p = Process(
        target=procedure,
        args=(table,),
        name=name
    )
    p.start()
    p.join(timeout=timeout)
    p.terminate()
    if p.exitcode is not None:
        p_value = queue.get()
        return p_value
```

</details>

### Выполнение с таймаутом

Удобная функция — хорошее решение, если от подпроцесса вам нужен только таймаут

<details>
<summary>Код</summary>

``` python
# pip install func-timeout
from func_timeout import func_timeout, FunctionTimedOut


def timeout_test(
    method: object,
    table: np.ndarray,
    timeout: int=10,
) -> float:

    try:
        p_value = func_timeout(timeout, method, args=(table,))
    except FunctionTimedOut:
        p_value = None

    return p_value
```

</details>

Кстати, для точного теста Фишера из `scipy` таймаут не нужен, поэтому он применяется только к методам, которые мы разбирали в разделе выше.

<details>
<summary>Код</summary>

``` python
%%time
fisher_exact(np.array([[10000, 4000], [12000, 5000]]))
```

</details>

    CPU times: total: 0 ns
    Wall time: 14 ms

    SignificanceResult(statistic=1.0416666666666667, pvalue=0.10488212218194087)

### Универсальная процедура

#### Логика

<details>
<summary>Код</summary>

``` python
from scipy.stats import chi2_contingency, fisher_exact


def _contingency_test(table: np.ndarray, criterion: str, timeout: int) -> dict:
    """
    Performs a test of independence of variables in a contingency table

    Parameters
    ----------
    table: np.ndarray
        Contingency matrix M x N
    criterion: str
        Test to be performed
    timeout: int
        Time limit for Fisher's exact test

    Returns
    -------
    dict: {
        "method": str,
        "p-value": float,
        "error": str (optional)
    }
    """
    if criterion not in {"chi-squared", "fisher-exact", "textbook"}:
        raise ValueError(
            "Incorrect type of criterion, "
            "should be one of the following: 'chi-squared', 'fisher-exact', 'textbook'"
        )

    # No timeout if "fisher-exact" criterion is set
    timeout = timeout + 10_000 * (criterion == "fisher-exact")

    result = dict.fromkeys(["method", "p-value"])

    try:
        if criterion == "textbook" and table.shape == (2, 2) and (table >= 10).all():
            result["method"] = "2x2 Pearson's chi-squared test with Yates"
            test = chi2_contingency(table, correction=True)
            result["p-value"] = test.pvalue
        elif criterion != "chi-squared" and table.shape == (2, 2):
            result["method"] = "2x2 Fisher's exact test in Python"
            test = fisher_exact(table)
            result["p-value"] = test.pvalue
        elif criterion == "chi-squared" or (criterion == "textbook" and np.sum(table >= 5) >= np.size(table) * 0.80):
            result["method"] = "NxM Pearson's chi-squared test w/o Yates"
            test = chi2_contingency(table, correction=False)
            result["p-value"] = test.pvalue
        else: # try Exact fisher test if doesn't take too much
            if np.size(table) > 10:
                name = "NxM Fisher's exact test in R"
                p_value = timeout_test(
                    R_fisher_exact_test, table, timeout
                )
            else:
                name = "NxM Fisher's exact test in Python"
                p_value = timeout_test(
                    NxM_Fisher_exact_test, table, timeout
                )
            result["method"] = name
            if p_value:
                result["p-value"] = p_value
            else:
                result["method"] = " ".join([
                    result["method"],
                    "timed out.",
                    "NxM Pearson's chi-squared test approximation applied"
                ])
                test = chi2_contingency(table, correction=False)
                result["p-value"] = test.pvalue

    except Exception as error:
        result["error"] = f"{error}"

    return result
```

</details>

Вот быстрый пример того, как это работает с заданной выше таблицей

<details>
<summary>Код</summary>

``` python
t = np.array([row[:2] for row in table[:5]])

_contingency_test(t, 'textbook', 5)
```

</details>

    {'method': "NxM Pearson's chi-squared test w/o Yates",
     'p-value': 0.00032439327665678783}

#### Валидация входных данных

Валидация — важный шаг, который не даёт конечным пользователям вызвать функцию неправильно

<details>
<summary>Код</summary>

``` python
def _validate_input(table: list[list]) -> np.array:

    try:
        array = np.array(table)
    except ValueError:
        raise ValueError(
            "Contingency table's rows must be of equal length."
        )

    try:
        array = array.astype(dtype=int)
    except ValueError:
        raise ValueError(
            "All cells must contain integer numbers."
        )

    if array.ndim != 2:
        raise ValueError(
            "Contigency table must be a 2-dimensional array."
        )

    if (array < 0).any():
        raise ValueError(
            "All cells must contain non-negative numbers."
        )

    if array.shape[0] == 2 and np.max(np.min(array, axis=1)) == 0:
        raise ValueError(
            "There are cells with zero expected count. "
            "Expectations must contain only positive numbers."
        )

    return array
```

</details>

#### Собираем всё вместе

<details>
<summary>Код</summary>

``` python
def general_contingency_test(table: list[list], criterion='textbook', timeout: int=10) -> dict:
    """
    Performs a test of independence of variables in a contingency table

    Parameters
    ----------
    table: list[list]
        matrix M x N,
        where M is the number of compared groups and N is the set of measures
    timeout: int
        Time limit for Fisher's exact test,
        if the calculation takes longer chi-squared test is applied instead

    Returns
    -------
    dict: {
        "method": str,
        "p-value": float,
        "error": str (optional)
    }
    """
    return _contingency_test(_validate_input(table), criterion, timeout)
```

</details>

Теперь, когда у нас есть общая процедура, посмотрим на несколько примеров её применения

<details>
<summary>Код</summary>

``` python
general_contingency_test(table, criterion='chi-squared')
```

</details>

    {'method': "NxM Pearson's chi-squared test w/o Yates",
     'p-value': 0.0020940807559433087}

<details>
<summary>Код</summary>

``` python
general_contingency_test([[1, 2, 3, 5, 6, 100, 2000], [4, 5, 6, 7, 8, 150, 1000]], timeout=10)
```

</details>

    {'method': "NxM Fisher's exact test in R timed out. NxM Pearson's chi-squared test approximation applied",
     'p-value': 5.060441099877772e-17}

## Логика, упакованная в библиотеку

Хорошая новость: вам не нужно повторять весь код, приведённый выше, — он уже входит в публичный Python-пакет `podlozhnyy_module`, который пригодится каждый раз, когда на работе нужно анализировать данные.

**Ключевые возможности библиотеки:**

-   **Автоматический выбор теста:** по умолчанию библиотека сама выбирает наиболее подходящий тест по учебниковым правилам, учитывая размер выборки и ожидаемые частоты в ячейках. Такой выбор обеспечивает корректность и точность результатов.
-   **Гибкость и контроль:** при желании пользователь может переопределить автоматический выбор и заставить библиотеку применить конкретный тест. Это особенно полезно, когда у исследователя есть априорные знания или предпочтения относительно теста.
-   **Удобный интерфейс:** интерфейс библиотеки интуитивно понятен и прост, так что проводить тесты для таблиц сопряжённости можно без лишнего кода и глубоких технических знаний.

``` python
# !pip install podlozhnyy-module==2.6-alpha

import podlozhnyy_module as pm
```

Применить библиотеку так же просто, как выполнить следующую команду

``` python
pm.contingency.general_contingency_test(table[:5], criterion='fisher-exact', timeout=1)
```

    {'method': "NxM Fisher's exact test in R", 'p-value': 0.0011288225617825118}

``` python
pm.contingency.general_contingency_test(table[:3], criterion='fisher-exact', timeout=1)
```

    {'method': "NxM Fisher's exact test in Python",
     'p-value': 0.0008451539443552633}

## Заключение: единый подход к тестам для таблиц сопряжённости

В этом ноутбуке мы рассмотрели разные аспекты тестов для таблиц сопряжённости, уделив особое внимание сравнению точного теста Фишера с тестом хи-квадрат. По ходу дела мы сопоставили реализации теста Фишера на Python и R и разобрали их сильные и слабые стороны с точки зрения производительности, точности и вычислительных затрат.

Мы также привели мощный инструмент — симуляции Монте-Карло, — с помощью которого читатели могут симулировать свои данные и в итоге применять в своей области правильные методы тестирования, давая бизнесу точные рекомендации.

Библиотека **podlozhnyy_module**: гибкое решение

Код из этого ноутбука аккуратно встроен в библиотеку `podlozhnyy_module`, которая даёт гибкое и удобное решение для тестов на таблицах сопряжённости. Библиотека позволяет выбрать наиболее подходящий тест по учебниковым правилам или переопределить поведение по умолчанию и принудительно применить конкретный тест, например точный тест Фишера или хи-квадрат.
