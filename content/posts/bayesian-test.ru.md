---
title: "Байесовский A/B-тест НЕ защищён от подглядывания"
summary: "Практическое руководство: примеры на PyMC, иерархические модели, функции потерь, HDI и безопасные правила остановки"
author: "Никита Подложный"
date: "2025-11-30"
format:
    hugo-md:
        output-file: "bayesian-test.md"
        html-math-method: katex
        code-fold: true
jupyter: python3
execute:
    enabled: false
    cache: true
tags:
    - ab-testing
    - bayesian-inference
    - monte-carlo
    - pymc
    - sequential-testing
categories:
    - posts
---

<!-- comment it out
<script src="https://cdnjs.cloudflare.com/ajax/libs/require.js/2.3.6/require.min.js" integrity="sha512-c3Nl8+7g4LMSTdrm621y7kf9v3SDPnhxLNhcjFJbKECVnmZHTdo+IRO05sNLTH/D3vA6u1X32ehoLC7WFVdheg==" crossorigin="anonymous"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/jquery/3.5.1/jquery.min.js" integrity="sha512-bLT0Qm9VnAYZDflyKcBaQ2gg0hSYNQrJ8RilYldYQ1FxQYoCLtUjuuRuZo+fjqhx/qtq/1itJ0C2ejDxltZVFg==" crossorigin="anonymous"></script>
<script type="application/javascript">define('jquery', [],function() {return window.jQuery;})</script>
<script src="https://unpkg.com/@jupyter-widgets/html-manager@*/dist/embed-amd.js" crossorigin="anonymous"></script>
-->


Этот интерактивный ноутбук показывает лаконичный и прагматичный подход к байесовскому A/B-тестированию на PyMC и аналитических формулах бета-биномиальной модели.

Что здесь есть:

-   Минимальный рабочий пример на PyMC, чтобы получить сэмплы из апостериорного распределения.
-   Пример иерархической модели для нескольких связанных тестов (сжатие, shrinkage).
-   Аналитическое бета-биномиальное обновление и формулы в замкнутом виде для PoS и Expected Loss.
-   Монте-Карло-стенд, который сравнивает частотные последовательные z-тесты с несколькими байесовскими правилами остановки.

TL;DR: апостериорные метрики вроде вероятности превосходства (Probability of Superiority, PoS) прекрасно подходят для интерпретации, но если смотреть на них, пока они не пересекут порог (подглядывание, peeking), вы сломаете гарантии по ошибкам. 🛑 Если вам важна доля ложноположительных результатов на длинной дистанции, используйте правила из теории принятия решений (Expected Loss) или метрики, учитывающие точность (HDI).

## 🥧 Часть 1: Простой кусочек PyMC

Начнём с основ: два варианта, A и B, и бинарный исход (конверсия: да/нет). Наша цель — с помощью марковских цепей сэмплировать вероятности успеха и понять, действительно ли A лучше B.

### Импорты

Подключаем PyMC и обязательные для DS и BI библиотеки.

<details>
<summary>Код</summary>

``` python
import pymc as pm
from pymc import Uniform, Bernoulli

from matplotlib import pyplot as plt

import seaborn as sns

import pandas as pd
import numpy as np

from scipy import stats as sts
```

</details>

### Симулируем наблюдаемые данные

Генерируем данные: два варианта с известными конверсиями. На практике здесь были бы реальные наблюдаемые счётчики из эксперимента.

``` python
a_default, b_default = 0.06, 0.04
a_count, b_count = 200, 150

rng = np.random.default_rng(seed=42)

a_bernoulli_samples = rng.binomial(n=1, p=a_default, size=a_count)
b_bernoulli_samples = rng.binomial(n=1, p=b_default, size=b_count)

print(
    "Point Estimate"
        f"\n- A: {a_bernoulli_samples.sum() / a_count :.3f}"
        f"\n- B: {b_bernoulli_samples.sum() / b_count :.3f}"
)
```

    Point Estimate
    - A: 0.040
    - B: 0.020

Быстрая проверка на адекватность: точечные оценки (наблюдаемые доли). Ниже сравним их с апостериорными оценками.

### Задаём байесовскую модель

Считаем вероятности успеха независимыми случайными величинами. Поскольку мы пока мало что знаем, берём равномерное априорное распределение (слабоинформативное — стандартный выбор для долей). Наблюдаемые данные (испытания Бернулли) задают правдоподобие. Ещё мы отслеживаем *детерминированную* разность $\Delta = A - B$ , — потому что именно она нас и интересует!

``` python
with pm.Model() as my_model:

    A_prior = Uniform('A_prior', lower=0, upper=1)
    B_prior = Uniform('B_prior', lower=0, upper=1)

    A_observed = Bernoulli('A_observed', p=A_prior, observed=a_bernoulli_samples)
    B_observed = Bernoulli('B_observed', p=B_prior, observed=b_bernoulli_samples)

    delta = pm.Deterministic("delta", A_prior - B_prior)
```

### Сэмплируем из апостериорного распределения

По умолчанию PyMC запускает сэмплер «No-U-Turn», чтобы получить сэмплы из совместного апостериорного распределения. Параметр `tune` задаёт число итераций прогрева (burn-in, они отбрасываются); `draws` — сохраняемые сэмплы, по которым и делается вывод.

``` python
with my_model:
    idata = pm.sample(draws=5000, tune=1000, cores=-1)
```

### Визуализируем апостериорные распределения

Строим апостериорные распределения каждого варианта и их разности. Вертикальная чёрная линия — истинная (заложенная при генерации) разность; красная отмечает ноль (нет разницы). Если апостериорное распределение разности не задевает ноль, вы что-то нащупали.

<details>
<summary>Код</summary>

``` python
# --- Setup Dark Mode ---
plt.style.use('dark_background')

# Ensure texts are white (sometimes needed depending on Jupyter setup)
plt.rcParams.update({
    "text.color": "white",
    "axes.labelcolor": "white",
    "xtick.color": "white",
    "ytick.color": "white"
})

fig, axes = plt.subplots(3, 1, figsize=(10, 10), constrained_layout=True)

# Neon colors for pop against dark background
colors = ['#00FFFF', '#FF00FF', '#32CD32'] # Cyan, Magenta, Lime

# --- Plot 1: Posterior P(A) ---
ax = axes[0]
data_a = idata.posterior['A_prior'].values.ravel()
ax.hist(data_a, bins=50, density=True, color=colors[0], alpha=0.7, 
        edgecolor='black', linewidth=1.2, label="Posterior $P(A)$")
ax.set_title("Posterior Probability of A", fontsize=14, loc='left', fontweight='bold')
ax.legend(loc='upper right', frameon=False)
ax.set_ylabel("Density")
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, alpha=0.3, linestyle='--')

# --- Plot 2: Posterior P(B) ---
ax = axes[1]
data_b = idata.posterior['B_prior'].values.ravel()
ax.hist(data_b, bins=50, density=True, color=colors[1], alpha=0.7, 
        edgecolor='black', linewidth=1.2, label="Posterior $P(B)$")
ax.set_title("Posterior Probability of B", fontsize=14, loc='left', fontweight='bold')
ax.legend(loc='upper right', frameon=False)
ax.set_ylabel("Density")
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, alpha=0.3, linestyle='--')

# --- Plot 3: Difference ---
ax = axes[2]
data_delta = idata.posterior['delta'].values.ravel()
ax.hist(data_delta, bins=50, density=True, color=colors[2], alpha=0.7, 
        edgecolor='black', linewidth=1.2, label="Difference ($A - B$)")
ax.set_title("Difference in Probabilities", fontsize=14, loc='left', fontweight='bold')
ax.set_ylabel("Density")
ax.set_xlabel("Delta Value")

# Vertical Lines
ax.axvline(a_default - b_default, color='white', linestyle=':', linewidth=2, label="Expected Diff")
ax.axvline(0, color='#FF4444', linestyle='-', linewidth=2, label="Zero Difference")

ax.legend(loc='upper right', frameon=False)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, alpha=0.3, linestyle='--')

# --- Saving with Transparent Background ---

# The magic argument is transparent=True + bbox_inches='tight' cuts off extra whitespace around the labels
# plt.savefig('dark_bayes_plot_transparent.png', dpi=300, bbox_inches='tight', transparent=True)
# to evaluate probability (idata.posterior['delta'].values > 0).mean()

plt.show()
```

</details>

<img src="/posts/bayesian-test/BayesianAB_files/figure-markdown_strict/fig-bayesian-plot-1-output-1.png" id="fig-bayesian-plot-1" alt="Рисунок 1: Апостериорные распределения конверсий вариантов A и B" />

<p style="text-align: center;">
Рисунок 1. Вероятность превосходства: 83.2%
</p>

## 🏗️ Часть 2: Иерархические модели (подход «Робин Гуда»)

Когда вы запускаете много связанных экспериментов или сравниваете несколько вариантов в одной области, иерархические (многоуровневые) модели — практичный способ позаимствовать силу у соседних групп. Они уменьшают дисперсию для маленьких групп (сжатие) и делают оценки стабильнее. Ниже — компактная реализация на PyMC, где вероятности групп моделируются как выборки из общего априорного распределения Beta(a, b).

Этот приём полезен, когда нужно вывести на дашборд сразу много результатов A/B-тестов или объединить информацию, если размеры выборок в тестах различаются.

### Что такое иерархические модели

В иерархической (многоуровневой) модели предполагается, что параметры всех групп связаны между собой и взяты из общего, вышестоящего распределения. Это общее распределение задаётся гиперпараметрами.

Все параметры уровня групп берутся из одного общего распределения с гиперпараметрами a и b. Например, вероятность в каждом тесте берётся из общего Beta(a,b), где a и b — тоже параметры, которые нужно оценить.

На оценку для любой отдельной группы влияют и её собственные данные, и данные всех остальных групп (через общие a и b). Это называется частичным объединением (partial pooling): a и b подбираются так, чтобы лучше всего описывать данные всех тестов, а затем вероятность каждого теста немного подтягивается к общему среднему, которое задают a и b.

Оценки для маленьких групп подтягиваются к среднему (этот процесс и называется сжатием), поэтому они получаются стабильнее и не такими экстремальными

### Какое распределение можно использовать?

Неинформативное априорное распределение для гиперпараметров бета-распределения:
$$p(a,b) \propto (a+b)^{-5/2}$$

Упрощение или аппроксимация априорного распределения Джеффриса для гиперпараметров бета-распределения, которое используется как сопряжённое априорное для биномиального или бернуллиевского правдоподобия (типичный случай в моделях множественного тестирования, например при оценке вероятности того, что нулевая гипотеза верна)

Если $a$ и $b$ — параметры формы бета-распределения, то настоящее априорное распределение Джеффриса задаётся через матрицу информации Фишера:

$$p(a,b) \propto \sqrt{\det(\mathbf{I}(a,b))}$$

Определитель матрицы информации Фишера для параметров бета-распределения — сложная функция, в которую входит тригамма-функция ($\psi'$). В частности, известное упрощение, которое применяют в некоторых задачах вычислительной байесовской статистики, связано со средним и общим эффективным числом наблюдений бета-распределения.

Величину $\tau = a+b$ часто интерпретируют как общий эффективный размер выборки (или точность) бета-распределения. Показатель $-5/2$ — конкретное значение, которое получается в одной из аппроксимаций, призванных ослабить влияние априорного распределения на апостериорное, — часто для стандартного отклонения или дисперсии исходного распределения.

### Пример

``` python
# --- 1. Data Definition ---
trials = np.array([842, 854, 862, 821, 839])
successes = np.array([27, 47, 69, 52, 35])

N_GROUPS = len(trials)
# Constraint for Beta parameters (a and b must be > 0)
ALPHA_MIN = 0.01

with pm.Model() as hierarchical_model:

    # --- 2. Hyper-parameter Priors (a and b) ---

    # The Beta shape parameters a and b must be positive.
    # We define them with a minimally informative uniform prior.
    a = pm.Uniform("a", lower=ALPHA_MIN, upper=100)
    b = pm.Uniform("b", lower=ALPHA_MIN, upper=100)

    # --- 3. Custom Precision Prior (pm.Potential) ---
    # The original prior was: log p(a, b) = log((a+b)^-2.5) = -2.5 * log(a + b)
    PRIOR_EXPONENT = -2.5

    # Use pm.Potential to add the custom log-prior term to the model's log(P)
    log_precision_prior = PRIOR_EXPONENT * np.log(a + b)
    pm.Potential("beta_precision_potential", log_precision_prior)

    # --- 4. Group-level Prior (occurrences) ---
    # 'occurrences' is the probability for each group
    # drawn from a Beta distribution defined by the hyper-parameters a and b.
    occurrences = pm.Beta("occurrences", alpha=a, beta=b, shape=N_GROUPS)

    # --- 5. Likelihood (l_obs) ---
    # The observed successes follow a Binomial distribution.
    likelihood = pm.Binomial("likelihood", n=trials, p=occurrences, observed=successes)

    # --- 6. Sampling ---
    # Sampling is now done with pm.sample()
    # 5000 draws, 1000 tune (burn-in)
    idata = pm.sample(draws=1000, tune=1000, cores=-1, chains=2, random_seed=13)

# To view the results:
print(pm.summary(idata))
```

<details>
<summary>Код</summary>

``` python
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# 1. Activate Dark Mode
plt.style.use('dark_background')

# 2. Use the figure-level function sns.displot
g = sns.displot(
    idata.posterior.occurrences[0, :, :].values, 
    kind='kde', # Use KDE for a smoother distribution line
    color='#00FFFF', # Neon Cyan for high contrast
    fill=True, 
    alpha=0.6,
    height=5, 
    aspect=1.5 # Set figure size/ratio
)

# 3. Apply final aesthetic touches to the single axis
ax = g.ax 
ax.set_title("Distribution of Occurrences", fontsize=16, loc='left', fontweight='bold', pad=20)
ax.set_xlabel("Occurrences Count", fontsize=12)
ax.set_ylabel("Density", fontsize=12)

# Ensure grid lines are subtle
ax.grid(True, alpha=0.3, linestyle='--')

# 4. Remove top and right spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.show()
```

</details>

<img src="/posts/bayesian-test/BayesianAB_files/figure-markdown_strict/fig-bayesian-plot-2-output-1.png" id="fig-bayesian-plot-2" alt="Рисунок 2: Распределение числа наблюдений для нескольких гипотез" />

<p style="text-align: center;">
Рисунок 2. Апостериорные вероятности в иерархической модели
</p>
<details>
<summary>Код</summary>

``` python
plt.style.use('dark_background')

diff_1_vs_4 = (idata.posterior.occurrences[:, :, 1] - idata.posterior.occurrences[:, :, 4]).values.ravel()
prob_v1_gt_v4 = (diff_1_vs_4 > 0).mean()

# Setup Figure and Axis
fig, ax = plt.subplots(figsize=(10, 5))

# Define color (Neon Magenta)
neon_color = '#FF00FF'

# 1. Create the KDE plot
sns.kdeplot(
    diff_1_vs_4, 
    ax=ax,
    fill=True, 
    color=neon_color, 
    alpha=0.6,
    linewidth=2,
    # The label includes the P(V1 > V4) calculation
    label=f"P(V1 > V4)"
)

# 2. Add Zero Line (Crucial for interpretation)
# This white dashed line marks the threshold for the probability calculation
ax.axvline(0, color='white', linestyle='--', linewidth=1.5, label="V1 = V4 (Zero Difference)")

# 3. Apply final aesthetic touches
ax.set_title(
    f"Posterior Distribution of Difference: V1 vs. V4", 
    fontsize=16, 
    loc='left', 
    fontweight='bold', 
    pad=20
)
ax.set_xlabel("V1 - V4 (Difference)", fontsize=12)
ax.set_ylabel("Density", fontsize=12)

# Clean up
ax.legend(loc='upper left', frameon=False, fontsize=10)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, alpha=0.3, linestyle='--')

plt.show()
```

</details>

<img src="/posts/bayesian-test/BayesianAB_files/figure-markdown_strict/fig-bayesian-plot-3-output-1.png" id="fig-bayesian-plot-3" alt="Рисунок 3: Апостериорное распределение разности" />

<p style="text-align: center;">
Рисунок 3. Вероятность превосходства: 88.7%
</p>

## ⚡ Часть 3: Жажда скорости (аналитические байесовские решения)

MCMC — это здорово, но иногда нужна скорость. Для любителей математики среди нас бета-биномиальная сопряжённость — чистая магия. ✨

Если у вас бета-априорное распределение и биномиальные данные, то апостериорное распределение — барабанная дробь — снова бета-распределение! Никакого сложного сэмплирования, только простая арифметика. Пусть априорное распределение — $Beta(\alpha, \beta)$, и мы наблюдали $k$ успехов в $n$ испытаниях, тогда апостериорное — $Beta(\alpha + k, \beta + n - k)$. Это сразу даёт решения в замкнутом виде для вероятности превосходства (PoS).

Допустим, монету подбросили десять раз и все десять раз выпал орёл. Какова вероятность получить орла при следующем броске?

Используем байесовский подход, где

$\mathcal{H}$ - гипотеза, $\mathcal{D}$ - данные

$P(\mathcal{H})$ - априорное распределение

$P(\mathcal{D} | \mathcal{H})$ - правдоподобие

$P(\mathcal{H} | \mathcal{D})$ - апостериорное распределение

$$ P(\mathcal{H} | \mathcal{D}) \propto P(\mathcal{D} | \mathcal{H}) P(\mathcal{H}) $$

Можно показать, что если

$$ P(\mathcal{H}) = {Beta}(p; \alpha, \beta) = \frac{\Gamma(\alpha + \beta)}{\Gamma(\alpha) \Gamma(\beta)} p^{\alpha-1}(1-p)^{\beta-1} $$

$$ P(\mathcal{D} | \mathcal{H}) = {Binom}(p; k, n) = C_{n}^{k} p^{k} (1-p)^{n-k} $$

Тогда

$$ P(\mathcal{H} | \mathcal{D}) = P(p | k, n) = {Beta}(p; \alpha + k, \beta + n - k) $$

Доказательство
$$ P(\mathcal{H} | \mathcal{D}) = \frac{P(\mathcal{D} | \mathcal{H}) P(\mathcal{H})}{P(\mathcal{D})} $$

$$ P(\mathcal{D} | \mathcal{H}) P(\mathcal{H}) = \biggl ( C_{n}^{k} \cdot p^{k} (1-p)^{n-k} \biggr ) \cdot \biggl ( \mathbf{\frac{\Gamma(\alpha+\beta)}{\Gamma(\alpha)\Gamma(\beta)}} \cdot p^{\alpha-1} (1-p)^{\beta-1} \biggr ) = C \cdot p^{\alpha+k-1}(1-p)^{\beta+n-k-1} $$

$$ P(\mathcal{D}) = \int_{0}^{1} P(\mathcal{D} | \mathcal{H}) P(\mathcal{H}) dp = C \cdot \int_{0}^{1} p^{\alpha+k-1} (1-p)^{\beta+n-k-1} dp = C \cdot B(\alpha+k, \beta+n-k)$$

Объединяя эти два равенства, видим, что биномиальная константа и константа бета-априорного распределения полностью сокращаются

$$ P(\mathcal{H} | \mathcal{D}) = \frac{1}{B(\alpha+k, \beta+n-k)} p^{\alpha+k-1}(1-p)^{\beta+n-k-1} = {Beta}(p; \alpha + k, \beta + n - k) $$

Конец доказательства

В случае неинформативного априорного $Beta(p; 1, 1)$, которое по сути задаёт равномерное распределение, бета-функцию можно записать короткой формулой через биномиальный коэффициент

$$ B(k+1, n-k+1) = \frac{\Gamma(k+1)\Gamma(n-k+1)}{\Gamma(n+2)} = \frac{k!(n-k)!}{(n+1)!} = \frac{1}{(n+1) C_{n}^{k}} $$

В нашем случае апостериорное распределение — ${Beta}(p; k + 1, n - k + 1)$

Значит, можно построить предсказательный интервал по моментам этого бета-распределения:

$$ \mu = \frac{\alpha}{\alpha + \beta} = \frac{k+1}{n+2} $$

Эта формула для $\mu$ также известна как правило следования Лапласа: чтобы оценить апостериорную вероятность для случайной выборки, к ней добавляют одно положительное и одно отрицательное наблюдение.

Добавим второй момент

$$ \sigma^2 = {\frac {\alpha \beta }{(\alpha +\beta )^{2}(\alpha +\beta +1)}} = \frac{(k+1)(n-k+1)}{(n+2)^2(n+3)} $$

``` python
mu = 11 / 12
sigma = (11 / 12 ** 2 / 13) ** 0.5

print(f"Hence 2 sigma predictive interval for 10/10 successful flips is {mu:.2%} ± {2 * sigma :.2%}")
print(f"Alternatively as a pair of bounds: {mu - 2 * sigma:.2%} - {min(1, mu + 2 * sigma):.2%}")
```

    Hence 2 sigma predictive interval for 10/10 successful flips is 91.67% ± 15.33%
    Alternatively as a pair of bounds: 76.34% - 100.00%

Но это не нормальное распределение, поэтому это и не 95% доверительный интервал: нужно взять квантиль бета-распределения или посчитать его точно. Результат похож на приближение, которое мы получаем через квантили нормального распределения.

``` python
l, r = sts.beta.ppf([0.05, 1.0], a=11, b=1)
print(f"Beta predictive interval {l:.2%} - {r:.2%}")
```

    Beta predictive interval 76.16% - 100.00%

Другой способ — получить это число аналитически из интегрального уравнения; результат полностью совпадает со значением из пакета stats.

$$ \int_{p_{crit}}^{1} (n+1) \cdot C_n^n \cdot p^n (1-p)^0 dp = 0.95 $$

$$ p_{crit} = \sqrt[n + 1]{0.05}$$

``` python
print(f"What makes it an easy computation: p is from {0.05 ** (1/11):.2%} - 100.00%")
```

    What makes it an easy computation: p is from 76.16% - 100.00%

Критерий, по которому принимается решение в аналитической модели A/B-эксперимента

$$ P(\lambda_B > \lambda_A) = \int_{p_B > p_A} P(p_A, p_B | \text{Data}) dp_A dp_B = \sum_{i=0}^{\alpha_B-1} \frac{B(\alpha_A+i, \beta_A+\beta_B)}{(\beta_B+i)B(1+i, \beta_B)B(\alpha_A, \beta_A)} $$

Эта формула получается применением известного математического тождества: вероятность того, что одна бета-распределённая величина меньше другой, можно выразить конечной суммой членов с бета-функцией, без сложного численного интегрирования. Поэтому формула вычислительно эффективна, и именно её предпочитают для точных байесовских расчётов в A/B-тестах.

### Правило трёх: когда успехов нет 💡

Правило трёх даёт простой способ записать приближённый 95% доверительный интервал в частном случае, когда не наблюдалось ни одного успеха, — $(0, 3/n)$, а по симметрии, если были одни успехи, — $(1 - 3/n, 1)$.

С другой стороны, математически, если все конверсии нулевые, можно просто записать уравнение для верхней границы

$(1-p)^n \geq \alpha$, где $\alpha = .05$, а значит, $n \leq log_{.95}(.05)$

Например: сколько испытаний нужно, чтобы поставить под сомнение нулевую гипотезу о том, что вероятность успеха равна нулю?

``` python
print("Approximate N:", int(3 / 0.05))
print("Exact N:", 1 + int((np.log(0.05) / np.log(0.95))))
```

    Approximate N: 60
    Exact N: 59

**Короткий совет на случай нуля успехов**: если вы запустили тест и не получили ни одной конверсии, не паникуйте. Используйте правило трёх: приближённая верхняя 95% граница — это просто 3/n. Это «вполне приличная» (и быстрая) оценка, для которой даже калькулятор не нужен.

## 😱 Часть 4: Неожиданный поворот (подглядывание)

Вот спорный момент: байесовское A/B-тестирование НЕ защищено от подглядывания. Миф: «Я могу смотреть на байесовские результаты когда угодно, и они всегда валидны!» Реальность: математически апостериорное распределение действительно валидно. НО если вы используете фиксированное правило вроде «Останавливаемся, когда вероятность \> 95%», со временем доля ложноположительных результатов вырастет. По сути, вы выуживаете значимость. Если вы останавливаетесь досрочно просто потому, что пересекли черту, вы попадаете в ту же ловушку, что и частотники, — но обо всём по порядку.

Чтобы сравнить правила остановки и мощность, в ноутбуке есть Монте-Карло-стенд. Он многократно симулирует эксперименты, применяет частотные последовательные z-тесты и несколько байесовских правил остановки (наивный порог по PoS, остановку по ожидаемым потерям (OLF) и комбинации HDI и PoS), а затем сравнивает доли ложноположительных результатов и средние размеры выборки на момент остановки.

<details>
<summary>Код</summary>

``` python
from typing import Callable

n_iterations = 1000

def min_sample_size(mde, mu, sigma, alpha=0.05, power=0.80) -> int:
    """
    Defines superiority one-side z-test sample size

    Args:
        mde: Relative uplift
        mu: Expected Value
        sigma: Square root of variance
        alpha: False Positive Rate, default = 0.05
        power: Experiment power, default = 0.80

    Returns:
        Required sample size to achieve the power
    """
    effect_size = abs(mde) * mu / sigma
    return int(((sts.norm.ppf(1 - alpha) + sts.norm.ppf(power)) / effect_size) ** 2)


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
        >>> stops_at([False, False, True, True], [50, 100, 150, 200])
        150
    """
    if len(is_significant) != len(sample_size):
        raise ValueError("Input arrays must have the same length.")
    w = np.where(is_significant)[0]
    return np.nan if len(w) == 0 else sample_size[w[0]]

def monte_carlo(
    bayesian_stop_rule,
    effect_size: float=0.10,
    aa_test: bool=True,
    alpha: float=0.05,
    peeks: int = 1,
) -> None:

    result = {
        'Frequentist': [],
        'Bayesian': [],
    }

    p = 0.20
    sigma = (p * (1 - p)) ** 0.5
    relative_effect = 0 if aa_test else effect_size

    N = min_sample_size(mde=effect_size, mu=p, sigma=sigma, alpha=alpha)
    n = int(N / peeks)

    print(f"Running {n_iterations} simulations with total sample size {N} that is achieved in {peeks} iterations of {n} size each")

    for seed in tqdm(range(n_iterations)):

        rng = np.random.default_rng(seed)
        binomial_samples = rng.binomial(n=n, p=p*(1+relative_effect), size=peeks)

        sizes = np.arange(n, N + 1, n)
        conversions = np.cumsum(binomial_samples)

        z_scores = [(success / trials - p) / np.sqrt(sigma ** 2 / trials) for success, trials in zip(conversions, sizes)]
        is_prob_high_enough = [
            bayesian_stop_rule(
                success=success,
                trials=trials,
                alpha=alpha,
                p=p,
                effect_size=effect_size
            ) for success, trials in zip(conversions, sizes)
        ]

        result['Frequentist'].append(stops_at(z_scores > sts.norm.ppf(1 - alpha), sizes))
        result['Bayesian'].append(stops_at(is_prob_high_enough, sizes))

    result = "\n".join([
        f"Frequentist Rejected Rate: {np.mean(~np.isnan(result['Frequentist']))}",
        f"Frequentist Required Sample Size: {int(np.nanmean(result['Frequentist']))}",
        f"Bayesian Rejected Rate: {np.mean(~np.isnan(result['Bayesian']))}",
        f"Bayesian Required Sample Size: {int(np.nanmean(result['Bayesian']))}",
    ])

    print(result)

    return

def POS(success: int, trials: int, alpha: float, p: float, **kwargs) -> bool:
    """ Probability of Superiority decision rule """
    return sts.beta.cdf(p, a = 1 + success, b = 1 + trials - success) < alpha
```

</details>

### Корректность

``` python
monte_carlo(bayesian_stop_rule=POS, peeks=1, aa_test=True)
```

    Running 1000 simulations with total sample size 2473 that is achieved in 1 iterations of 2473 size each
    Frequentist Rejected Rate: 0.06
    Frequentist Required Sample Size: 2473
    Bayesian Rejected Rate: 0.06
    Bayesian Required Sample Size: 2473

<script type="application/vnd.jupyter.widget-view+json">
{"model_id":"44b0480eba1e40c9b338530f3f80ec4a","version_major":2,"version_minor":0,"quarto_mimetype":"application/vnd.jupyter.widget-view+json"}
</script>

``` python
monte_carlo(bayesian_stop_rule=POS, peeks=5, aa_test=True)
```

    Running 1000 simulations with total sample size 2473 that is achieved in 5 iterations of 494 size each
    Frequentist Rejected Rate: 0.126
    Frequentist Required Sample Size: 1015
    Bayesian Rejected Rate: 0.126
    Bayesian Required Sample Size: 1015

<script type="application/vnd.jupyter.widget-view+json">
{"model_id":"b64b5f4cc2af46028d5703ada98c4528","version_major":2,"version_minor":0,"quarto_mimetype":"application/vnd.jupyter.widget-view+json"}
</script>

### Мощность A/B-дизайна

``` python
monte_carlo(bayesian_stop_rule=POS, peeks=5, aa_test=False)
```

    Running 1000 simulations with total sample size 2473 that is achieved in 5 iterations of 494 size each
    Frequentist Rejected Rate: 0.855
    Frequentist Required Sample Size: 1146
    Bayesian Rejected Rate: 0.855
    Bayesian Required Sample Size: 1146

<script type="application/vnd.jupyter.widget-view+json">
{"model_id":"4648418bceed45a5b8d3434c04e36104","version_major":2,"version_minor":0,"quarto_mimetype":"application/vnd.jupyter.widget-view+json"}
</script>

Это важное наблюдение, и оно указывает на распространённое заблуждение о байесовском A/B-тестировании:

Нет, стандартный байесовский подход по умолчанию не справляется с подглядыванием (опциональной остановкой), если ваша цель — контролировать частотную вероятность ошибки I рода (долю ложноположительных результатов).

Байесовская интерпретация результатов остаётся корректной в любой момент, но если использовать фиксированный порог (например, останавливаться, когда $P(A > B) > 95\%$) и проверять многократно, доля ложноположительных результатов на множестве гипотетических экспериментов вырастет — ровно как и в частотном подходе.

Что НЕ затрагивается (преимущество байесовского подхода): апостериорное распределение и вероятность превосходства — они всегда корректны, когда бы вы ни посмотрели на данные.

Что затрагивается (проблема подглядывания): проблема возникает, когда вы используете фиксированное правило принятия решения (вроде порога $95\%$), чтобы досрочно остановить тест по его результату.

Миф: распространённое утверждение, что «байесовское тестирование защищено от подглядывания», сильно преувеличено. Оно защищено только в том смысле, что апостериорное распределение всегда математически корректно. И не защищено в том смысле, что не предотвращает рост частотной ошибки I рода, если использовать простой фиксированный порог остановки

## 🛡️ Часть 5: Как подглядывать безопасно

### Как байесовские методы на самом деле справляются с подглядыванием

Чтобы безопасно подглядывать и досрочно останавливать тест в байесовской постановке, решение нужно основывать на метрике, которая учитывает цену неверного решения, а не только вероятность разницы.

Корректная байесовская процедура — останавливаться, когда:
- Ожидаемые потери (Expected Loss, EL) минимальны: тест останавливается, когда ожидаемые потери от выбора неоптимального варианта опускаются ниже приемлемого для бизнеса порога $\epsilon$. Так неопределённость учитывается сама собой.13 Если апостериорные распределения ещё широкие (высокая неопределённость), потери будут большими, и вы не остановитесь.

$$ E[L](p_a > p_b) = \int_0^1\int_0^1L(p_a,p_b, p_a > p_b)P(p_a|a,b,n_a,k_a)P(p_b|a,b,n_b,k_b)dp_adp_b $$

-   Последовательные дизайны (например, многорукие бандиты): методы вроде Thompson Sampling по своей природе байесовские и последовательные. У них нет правила остановки на основе вероятностей ошибок; они просто выбирают, какой вариант показать следующим, исходя из апостериорного распределения. В результате больше трафика естественным образом уходит вероятному победителю, и эксперимент получается эффективным без фиксированного размера выборки.

### Пример применения функции потерь

Определим функцию упущенной выгоды (Opportunity Loss Function) $L(p_A, p_B)$ — это сожаление (regret), которое мы испытываем, выбрав не лучший вариант. Если мы выбираем B, потери возникают, только если $p_A > p_B$: $$L(\text{Choose B}) = \max(0, p_A - p_B)$$ Если выбираем A, потери возникают, только если $p_B > p_A$: $$L(\text{Choose A}) = \max(0, p_B - p_A)$$

С помощью известных свойств и тождеств для бета-функции этот сложный двойной интеграл для функции упущенной выгоды можно преобразовать в сумму в замкнутом виде:

$$ EL_A = \sum_{i=0}^{\alpha_B-1} \frac{\alpha_A \cdot B(\alpha_A+i+1, \beta_A+\beta_B)}{\beta_A \cdot B(i+1, \beta_B) \cdot B(\alpha_A, \beta_A)} - \sum_{i=0}^{\alpha_B-1} \frac{\alpha_B \cdot B(\alpha_A+i, \beta_A+\beta_B+1)}{(\beta_B+i) \cdot B(i+1, \beta_B) \cdot B(\alpha_A, \beta_A)} $$

Формула для одновыборочного теста против эталонного значения $\lambda_0$:

$$ EL_A = \lambda_0 \cdot I_{\lambda_0}(\alpha, \beta) - \frac{\alpha}{\alpha+\beta} \cdot I_{\lambda_0}(\alpha+1, \beta) $$

Замечание по реализации на Python: `betainc` $(\alpha, \beta, \lambda)$ вычисляет $I_{\lambda}(\alpha, \beta)$, что эквивалентно `sts.beta.cdf`$(\lambda, \alpha, \beta)$

<details>
<summary>Код</summary>

``` python
from scipy.special import betainc

def calculate_opportunity_loss_one_sample(
    k: int,
    n: int,
    lambda_0: float,
    prior_alpha: int = 1,
    prior_beta: int = 1,
) -> float:
    """
    Calculates the Expected Loss of choosing the observed variant against
    a benchmark using the analytical formula. Absolute value of conversion loss.
    Non-informative conjugate prior is used by Default.

    Args:
        k (int): Observed successes (conversions).
        n (int): Observed trials (sizes).
        lambda_0 (float): The fixed conversion rate benchmark.
        prior_alpha (int): Prior alpha hyper-parameter.
        prior_beta (int): Prior beta hyper-parameter.

    Returns:
        float: The Expected Loss of choosing the observed variant.
    """

    # Calculate Posterior Parameters (alpha and beta)
    alpha = k + prior_alpha
    beta = n - k + prior_beta

    # --- Term 1: Probability of Loss ---
    # Calculates I_lambda_bench(alpha, beta) = P(lambda_obs < lambda_bench)
    # The term is: lambda_bench * P(lambda_obs < lambda_bench)
    term1 = lambda_0 * betainc(alpha, beta, lambda_0)

    # --- Term 2: Weighted Expected Value ---
    # The fraction part: alpha / (alpha + beta) is the mean of Beta(alpha, beta)
    term2 = alpha / (alpha + beta) * betainc(alpha + 1, beta, lambda_0)

    return term1 - term2
```

</details>

Частотный подход: нужно собрать $N$ наблюдений, чтобы с вероятностью $1-\beta$ обнаружить разницу размером $MDE$ (минимальный детектируемый эффект) при ошибке $\alpha$.

Байесовский подход: останавливаем тест, когда средние потенциальные потери от выбора неоптимального варианта меньше $\epsilon$ процентных пунктов. Выбирая маленькое $\epsilon$, вы гарантируете, что тест будет идти, пока потенциальное будущее сожаление (потери) не станет совсем низким, — это даёт высокую уверенность в итоговом решении и при этом сохраняет возможность безопасно подглядывать

Дополним процедуру Монте-Карло ещё одним байесовским правилом остановки

<details>
<summary>Код</summary>

``` python
def OLF(success: int, trials: int, p: float, effect_size: float, **kwargs) -> bool:
    """Opportunity Loss Function stopping rule. Epsilon is usually set to a fraction of MDE"""
    fraction = 1 / 100
    epsilon = fraction * effect_size * p
    return calculate_opportunity_loss_one_sample(success, trials, lambda_0=p) < epsilon
```

</details>

``` python
monte_carlo(bayesian_stop_rule=OLF, peeks=30, aa_test=True)
```

    Running 1000 simulations with total sample size 2473 that is achieved in 30 iterations of 82 size each
    Frequentist Rejected Rate: 0.249
    Frequentist Required Sample Size: 590
    Bayesian Rejected Rate: 0.21
    Bayesian Required Sample Size: 839

<script type="application/vnd.jupyter.widget-view+json">
{"model_id":"c8ce647a050042cb9f76ffdb377c8e33","version_major":2,"version_minor":0,"quarto_mimetype":"application/vnd.jupyter.widget-view+json"}
</script>

Итак, функция потерь не спасает от проблемы подглядывания — она даже уязвимее, чем привычный подход с p-value

Нам нужен ещё один кусочек пазла ...

### Here comes the sun 🌤️ ... и HDI

Highest Density Interval — интервал наибольшей плотности (иногда его называют Highest Posterior Density Interval).

Определение: $X\%$ HDI — самый узкий интервал, который содержит $X\%$ вероятностной массы апостериорного распределения.

Смысл: это байесовский аналог частотного доверительного интервала (CI), но, в отличие от CI, здесь можно утверждать, что с вероятностью $X\%$ истинное значение параметра (например, истинная конверсия) лежит внутри HDI.

Ширина HDI — это просто (верхняя граница - нижняя граница). Это прямая и интуитивная мера оставшейся неопределённости. Широкий HDI означает, что апостериорное распределение плоское и неопределённое; узкий — что у него острый пик и оценка уверенная.

<details>
<summary>Код</summary>

``` python
import arviz as az

def calculate_beta_hdi_width(alpha: float, beta: float, hdi_prob=0.95, num_samples=10_000) -> float:
    """
    Calculates the Highest Density Interval (HDI) for a Beta distribution
    using Monte Carlo sampling and the arviz library.

    The calculation of the HDI is an iterative process that must find
    the interval boundary points where the probability density is equal,
    while the area between the points equals the target probability.

    Since Beta distribution is generally not symmetrical, the HDI bounds are not
    the same as the quantiles, which is why a specialized function is needed.

    Args:
        alpha (float): The posterior alpha parameter (k_obs + prior_alpha).
        beta (float): The posterior beta parameter (n_obs - k_obs + prior_beta).
        hdi_prob (float): The target probability mass (e.g., 0.95 for 95% HDI).
        num_samples (int): Number of samples to draw for Monte Carlo calculation.

    Returns:
        tuple: (lower_bound, upper_bound, width)
    """
    posterior_samples = sts.beta.rvs(a=alpha, b=beta, size=num_samples)

    # designed to work on posterior samples
    hdi_interval = az.hdi(posterior_samples, hdi_prob=hdi_prob)

    lower_bound = hdi_interval[0]
    upper_bound = hdi_interval[1]

    return upper_bound - lower_bound
```

</details>

Давайте ещё раз обновим Монте-Карло и добавим комбинированную остановку по PoS и HDI — они отвечают за бизнес-смысл и статистическую надёжность соответственно. Обратите внимание: плотность HDI сильно влияет на вывод, так что лучше поэкспериментировать и подобрать подходящую для ваших данных.

<details>
<summary>Код</summary>

``` python
print(f"Width is multiplied by {round(calculate_beta_hdi_width(100, 100, .99) / calculate_beta_hdi_width(100, 100, 0.8), 2)} when increase required density from 0.8 to 0.99")
```

</details>

    Width is multiplied by 1.98 when increase required density from 0.8 to 0.99

<details>
<summary>Код</summary>

``` python
def HDI(success: int, trials: int, alpha: float, p: float, effect_size: float) -> bool:
    """ PoS combined with 95% HDI stopping rule """
    return (
        # checks if 95% of posterior distribution is narrow enough and lays in ± MDE
        (calculate_beta_hdi_width(1 + success, 1 + trials - success) < 2 * effect_size * p)
        # checks if posterior distribution by 95% chance better
        and POS(success, trials, alpha, p)
    )
```

</details>

Корректность

``` python
monte_carlo(bayesian_stop_rule=OLF, peeks=1, aa_test=True)
```

    Running 1000 simulations with total sample size 2473 that is achieved in 1 iterations of 2473 size each
    Frequentist Rejected Rate: 0.06
    Frequentist Required Sample Size: 2473
    Bayesian Rejected Rate: 0.069
    Bayesian Required Sample Size: 2473

<script type="application/vnd.jupyter.widget-view+json">
{"model_id":"bb0d04680b55411c97e9aa6e2e52ca2d","version_major":2,"version_minor":0,"quarto_mimetype":"application/vnd.jupyter.widget-view+json"}
</script>

``` python
monte_carlo(bayesian_stop_rule=HDI, peeks=10, aa_test=True)
```

    Running 1000 simulations with total sample size 2473 that is achieved in 10 iterations of 247 size each
    Frequentist Rejected Rate: 0.193
    Frequentist Required Sample Size: 876
    Bayesian Rejected Rate: 0.1
    Bayesian Required Sample Size: 1924

<script type="application/vnd.jupyter.widget-view+json">
{"model_id":"9f64a18492b04c9a89a896b63ecf0b6a","version_major":2,"version_minor":0,"quarto_mimetype":"application/vnd.jupyter.widget-view+json"}
</script>

Мощность

``` python
monte_carlo(bayesian_stop_rule=HDI, peeks=5, aa_test=False)
```

    Running 1000 simulations with total sample size 2473 that is achieved in 5 iterations of 494 size each
    Frequentist Rejected Rate: 0.855
    Frequentist Required Sample Size: 1146
    Bayesian Rejected Rate: 0.818
    Bayesian Required Sample Size: 2035

<script type="application/vnd.jupyter.widget-view+json">
{"model_id":"5dbeef9db69f4f3696d4f7f85db7b7cb","version_major":2,"version_minor":0,"quarto_mimetype":"application/vnd.jupyter.widget-view+json"}
</script>

HDI в паре с вероятностью превосходства — хороший критерий, хотя и очень строгий, если поднять требуемую плотность HDI с 80% до уровня выше 95%; тогда ему нужен больший размер выборки, чем частотному подходу.

Комбинация проверок HDI и PoS делает критерий менее чувствительным к подглядыванию, но полностью защищённым от него он всё же не становится.

### Обзор правил остановки

В этой таблице разобраны три распространённых критерия байесовского A/B-тестирования: что каждый из них делает и насколько он **устойчив к подглядыванию** (слишком ранней остановке теста из-за случайных колебаний).

| Критерий                             | Что измеряет / определение                                                                                                  | Устойчивость к подглядыванию                                                                                                                                                |
|:-----------------------|:-----------------------|:-----------------------|
| **Вероятность превосходства (PoS)** | Показывает, как часто в апостериорном распределении $\lambda_B$ больше $\lambda_A$ (т.е. $P(\lambda_B > \lambda_A)$). | **Низкая устойчивость.** Ранний шум или временные колебания могут быстро и ложно пересечь порог. |
| **Ожидаемые потери (EL)**               | Показывают средние **издержки или сожаление** от выбора худшего варианта. | **Высокая устойчивость.** Требует, чтобы апостериорное распределение было **достаточно узким** и потенциальные потери (сожаление) были малы, — это не даёт остановиться преждевременно. |
| **Ширина HDI**                        | Показывает **точность** или **неопределённость** апостериорного распределения (например, ширину 95% байесовского доверительного интервала (credible interval)). | **Высокая устойчивость.** Заставляет тест продолжаться, пока неопределённость не станет **низкой** (HDI узкий), независимо от апостериорного среднего, — так данных гарантированно набирается достаточно. |

## 📝 Выводы и практические рекомендации

-   Используйте апостериорное распределение (и PoS), чтобы *интерпретировать* результаты, но для бизнес-решений предпочитайте остановку на основе теории решений: останавливайтесь, когда ожидаемые потери от выбора неоптимального варианта ниже допустимого порога.
-   Комбинируйте HDI (точность) с PoS (направление) — получится консервативное и безопасное правило остановки, но более высокие пороги плотности HDI требуют больших выборок.
-   Если вариантов много или группы маленькие, иерархические модели дают более надёжные оценки за счёт частичного объединения.
-   Если ваша цель — гарантировать частотные свойства (например, контроль ошибки I рода при подглядывании), явно спроектируйте последовательную процедуру: групповой последовательный тест с функцией расходования альфы (alpha spending function) или подход always valid inference — в [руководстве по последовательному тестированию](https://npodlozhniy.github.io/ru/posts/sequential-testing/) есть всё, что нужно знать

Что ещё можно попробовать:
- Заменить равномерные априорные распределения информативными, основанными на знании предметной области, если такие есть.
- Попробовать Thompson Sampling для непрерывного распределения трафика вместо остановки при фиксированной выборке.
- Визуализировать траектории апостериорных распределений и компромиссы между правилами остановки на симулированных подглядах.

Спасибо, что дочитали! Смело форкайте этот ноутбук, экспериментируйте с собственным трафиком и порогами потерь, оставляйте реакции под постом — и пусть ваши апостериорные распределения всегда будут узкими!

<script type=application/vnd.jupyter.widget-state+json>
{"state":{"0181731c3e7e4f5886dd418d811ebd9e":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"0554d93f7dfc4c33b270fed6a8c731b1":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLStyleModel","state":{"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLStyleModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"StyleView","background":null,"description_width":"","font_size":null,"text_color":null}},"05924aeff1f54bf58cafc79de6f4cd1c":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLStyleModel","state":{"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLStyleModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"StyleView","background":null,"description_width":"","font_size":null,"text_color":null}},"07aefbc23958493cadf61a3f7d2ff449":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLStyleModel","state":{"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLStyleModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"StyleView","background":null,"description_width":"","font_size":null,"text_color":null}},"0962f908e5ac479d9ac335cb7fb1d3bc":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"HTMLView","description":"","description_allow_html":false,"layout":"IPY_MODEL_fbdcd143a2d8422b854acebbb0836f4d","placeholder":"​","style":"IPY_MODEL_0bacea67b70b47678da4114c670622eb","tabbable":null,"tooltip":null,"value":" 1000/1000 [00:00&lt;00:00, 1571.80it/s]"}},"097ea0be9e6540fea1f6e37723965b49":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"HTMLView","description":"","description_allow_html":false,"layout":"IPY_MODEL_b0780cbcf67543e4abec37637e0b9e29","placeholder":"​","style":"IPY_MODEL_e9a4b7f06616455784758576ea78ca50","tabbable":null,"tooltip":null,"value":"100%"}},"0bacea67b70b47678da4114c670622eb":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLStyleModel","state":{"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLStyleModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"StyleView","background":null,"description_width":"","font_size":null,"text_color":null}},"0e4900c9d34448cc9300f7b4916479a7":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"HTMLView","description":"","description_allow_html":false,"layout":"IPY_MODEL_188043e6369142cfaa1b38fcd1fb521e","placeholder":"​","style":"IPY_MODEL_a98e46b8237c463e9fe8a9eacbe5fe64","tabbable":null,"tooltip":null,"value":" 1000/1000 [00:16&lt;00:00, 59.57it/s]"}},"12b7239b009d469a86a2682da9e62f10":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"1661914f8d204fc0b4cef9f0f5cd39a3":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"1747c39aeb1c4b8385942369bbec3ad7":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"188043e6369142cfaa1b38fcd1fb521e":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"210c2eefb8d74134a10a25821824da79":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"35e2327e3b684962a1d3fc681b715f9c":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"FloatProgressModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"FloatProgressModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"ProgressView","bar_style":"success","description":"","description_allow_html":false,"layout":"IPY_MODEL_210c2eefb8d74134a10a25821824da79","max":1000,"min":0,"orientation":"horizontal","style":"IPY_MODEL_83fbbfa362a948359151ec0e17a0399d","tabbable":null,"tooltip":null,"value":1000}},"3a83457f00be47ef8fc554c7f7b8517b":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"3c21633b81d44236a7df49cde47eca47":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLStyleModel","state":{"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLStyleModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"StyleView","background":null,"description_width":"","font_size":null,"text_color":null}},"3c42a4d930324bd88406ae5388ddeb0a":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"FloatProgressModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"FloatProgressModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"ProgressView","bar_style":"success","description":"","description_allow_html":false,"layout":"IPY_MODEL_3a83457f00be47ef8fc554c7f7b8517b","max":1000,"min":0,"orientation":"horizontal","style":"IPY_MODEL_8ab523655e834570af9b70fa6d1183dd","tabbable":null,"tooltip":null,"value":1000}},"3f1594d73f1f49e4a38ec80e9622e820":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLStyleModel","state":{"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLStyleModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"StyleView","background":null,"description_width":"","font_size":null,"text_color":null}},"3f306533888f4810a2576ca380f5cd51":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"ProgressStyleModel","state":{"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"ProgressStyleModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"StyleView","bar_color":null,"description_width":""}},"44b0480eba1e40c9b338530f3f80ec4a":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HBoxModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HBoxModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"HBoxView","box_style":"","children":["IPY_MODEL_f61f94b740a54a48b61f483eb9300723","IPY_MODEL_ab9afaf12fee40c1a21c02b59f40bd41","IPY_MODEL_d1c458e4ae4644608d5096c26d093061"],"layout":"IPY_MODEL_4a6d6934fb8d4396b0acaa493989c358","tabbable":null,"tooltip":null}},"4648418bceed45a5b8d3434c04e36104":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HBoxModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HBoxModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"HBoxView","box_style":"","children":["IPY_MODEL_bcc95361668d4390bb257a7b843e4ed9","IPY_MODEL_35e2327e3b684962a1d3fc681b715f9c","IPY_MODEL_da97c3b36cd74cafb0a46f1ba8966fff"],"layout":"IPY_MODEL_4d2bd273d5c340d79d6853ac4e39b63c","tabbable":null,"tooltip":null}},"49d1a84abc9b4807967d5109322735db":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"4a6d6934fb8d4396b0acaa493989c358":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"4d2bd273d5c340d79d6853ac4e39b63c":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"4f16c40cea8b4f5890d36a17cc525cac":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"HTMLView","description":"","description_allow_html":false,"layout":"IPY_MODEL_5ef167be804746fdbbf7b62c01253249","placeholder":"​","style":"IPY_MODEL_a8d4a21db8c14e139850f9375e826814","tabbable":null,"tooltip":null,"value":"100%"}},"54ab74155fff46768e46e7d042c82bb1":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"54deea47056043d3a45590c3857fffd4":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"5d2b15f2353f4ab7884060d588a68800":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"FloatProgressModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"FloatProgressModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"ProgressView","bar_style":"success","description":"","description_allow_html":false,"layout":"IPY_MODEL_12b7239b009d469a86a2682da9e62f10","max":1000,"min":0,"orientation":"horizontal","style":"IPY_MODEL_bc5772f963a6403cad16a9acb93e1dce","tabbable":null,"tooltip":null,"value":1000}},"5dbeef9db69f4f3696d4f7f85db7b7cb":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HBoxModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HBoxModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"HBoxView","box_style":"","children":["IPY_MODEL_097ea0be9e6540fea1f6e37723965b49","IPY_MODEL_9ff46d370eef4689a6efe1e63fcccb96","IPY_MODEL_9f40db484b314e66a32b9ba0efce260b"],"layout":"IPY_MODEL_0181731c3e7e4f5886dd418d811ebd9e","tabbable":null,"tooltip":null}},"5ef167be804746fdbbf7b62c01253249":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"6574bc8f963740b8929eb2a0e770ab7a":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"FloatProgressModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"FloatProgressModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"ProgressView","bar_style":"success","description":"","description_allow_html":false,"layout":"IPY_MODEL_a5db07c447e24909b4b0dce01e17ab40","max":1000,"min":0,"orientation":"horizontal","style":"IPY_MODEL_3f306533888f4810a2576ca380f5cd51","tabbable":null,"tooltip":null,"value":1000}},"6825e9a3aa7d44fda10d8ec64acf056d":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"HTMLView","description":"","description_allow_html":false,"layout":"IPY_MODEL_c9ee3fe4ac904e4f838321673281b3d4","placeholder":"​","style":"IPY_MODEL_f2a2496263bb4b9dacbfabaf91f5d9a2","tabbable":null,"tooltip":null,"value":"100%"}},"6a970a6dd66d45c0927d614586daf792":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"HTMLView","description":"","description_allow_html":false,"layout":"IPY_MODEL_49d1a84abc9b4807967d5109322735db","placeholder":"​","style":"IPY_MODEL_3f1594d73f1f49e4a38ec80e9622e820","tabbable":null,"tooltip":null,"value":" 1000/1000 [00:00&lt;00:00, 1555.70it/s]"}},"83fbbfa362a948359151ec0e17a0399d":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"ProgressStyleModel","state":{"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"ProgressStyleModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"StyleView","bar_color":null,"description_width":""}},"8ab523655e834570af9b70fa6d1183dd":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"ProgressStyleModel","state":{"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"ProgressStyleModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"StyleView","bar_color":null,"description_width":""}},"9c4649fe4645490795bf4709c74bae66":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"HTMLView","description":"","description_allow_html":false,"layout":"IPY_MODEL_f899e84351a147edbd2be712c214197b","placeholder":"​","style":"IPY_MODEL_a7e642821b9546fab95641336bb47695","tabbable":null,"tooltip":null,"value":" 1000/1000 [00:00&lt;00:00, 1175.91it/s]"}},"9d98642b7d27440788e99d1915949fc8":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"9dd589fcc9ea45ca8cf36a4716ea632d":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"9ed474f75820407f9bfa7468ce7bbb04":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"9f40db484b314e66a32b9ba0efce260b":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"HTMLView","description":"","description_allow_html":false,"layout":"IPY_MODEL_baeeae25db614d0a8d8b79a07f3c3c46","placeholder":"​","style":"IPY_MODEL_07aefbc23958493cadf61a3f7d2ff449","tabbable":null,"tooltip":null,"value":" 1000/1000 [00:08&lt;00:00, 116.80it/s]"}},"9f64a18492b04c9a89a896b63ecf0b6a":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HBoxModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HBoxModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"HBoxView","box_style":"","children":["IPY_MODEL_fa391050a9914997b77bb38b97d756e5","IPY_MODEL_6574bc8f963740b8929eb2a0e770ab7a","IPY_MODEL_0e4900c9d34448cc9300f7b4916479a7"],"layout":"IPY_MODEL_9ed474f75820407f9bfa7468ce7bbb04","tabbable":null,"tooltip":null}},"9ff46d370eef4689a6efe1e63fcccb96":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"FloatProgressModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"FloatProgressModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"ProgressView","bar_style":"success","description":"","description_allow_html":false,"layout":"IPY_MODEL_54ab74155fff46768e46e7d042c82bb1","max":1000,"min":0,"orientation":"horizontal","style":"IPY_MODEL_c4a1ec09f9404fafbe02066da169514d","tabbable":null,"tooltip":null,"value":1000}},"a5db07c447e24909b4b0dce01e17ab40":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"a6451f818dc048aa842b021e8e94a5ad":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLStyleModel","state":{"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLStyleModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"StyleView","background":null,"description_width":"","font_size":null,"text_color":null}},"a7e642821b9546fab95641336bb47695":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLStyleModel","state":{"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLStyleModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"StyleView","background":null,"description_width":"","font_size":null,"text_color":null}},"a8d4a21db8c14e139850f9375e826814":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLStyleModel","state":{"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLStyleModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"StyleView","background":null,"description_width":"","font_size":null,"text_color":null}},"a98e46b8237c463e9fe8a9eacbe5fe64":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLStyleModel","state":{"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLStyleModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"StyleView","background":null,"description_width":"","font_size":null,"text_color":null}},"ab9afaf12fee40c1a21c02b59f40bd41":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"FloatProgressModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"FloatProgressModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"ProgressView","bar_style":"success","description":"","description_allow_html":false,"layout":"IPY_MODEL_d2a993f8a6964c4a81c829cedf79b5cd","max":1000,"min":0,"orientation":"horizontal","style":"IPY_MODEL_e6742189ef95428ba32b4f3c017802c7","tabbable":null,"tooltip":null,"value":1000}},"aeb31422aa1046728e09396a8bd29f91":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"b0780cbcf67543e4abec37637e0b9e29":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"b64b5f4cc2af46028d5703ada98c4528":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HBoxModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HBoxModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"HBoxView","box_style":"","children":["IPY_MODEL_6825e9a3aa7d44fda10d8ec64acf056d","IPY_MODEL_5d2b15f2353f4ab7884060d588a68800","IPY_MODEL_9c4649fe4645490795bf4709c74bae66"],"layout":"IPY_MODEL_f0adcdd3da4847b18e4bcdc20a845078","tabbable":null,"tooltip":null}},"b913916eee934b66940d06a8e48457b6":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"ba80dad4887445dca7aa63ebca2e3974":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLStyleModel","state":{"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLStyleModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"StyleView","background":null,"description_width":"","font_size":null,"text_color":null}},"baeeae25db614d0a8d8b79a07f3c3c46":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"bb0d04680b55411c97e9aa6e2e52ca2d":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HBoxModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HBoxModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"HBoxView","box_style":"","children":["IPY_MODEL_e66faca9c6a34064801a112eb58cf80f","IPY_MODEL_e4fd4829079644148b0a2dd17b5efba6","IPY_MODEL_6a970a6dd66d45c0927d614586daf792"],"layout":"IPY_MODEL_54deea47056043d3a45590c3857fffd4","tabbable":null,"tooltip":null}},"bc5772f963a6403cad16a9acb93e1dce":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"ProgressStyleModel","state":{"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"ProgressStyleModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"StyleView","bar_color":null,"description_width":""}},"bcc95361668d4390bb257a7b843e4ed9":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"HTMLView","description":"","description_allow_html":false,"layout":"IPY_MODEL_1747c39aeb1c4b8385942369bbec3ad7","placeholder":"​","style":"IPY_MODEL_3c21633b81d44236a7df49cde47eca47","tabbable":null,"tooltip":null,"value":"100%"}},"bda4a8aa7b894945be5c9e33fb15a431":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"c4a1ec09f9404fafbe02066da169514d":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"ProgressStyleModel","state":{"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"ProgressStyleModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"StyleView","bar_color":null,"description_width":""}},"c8ce647a050042cb9f76ffdb377c8e33":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HBoxModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HBoxModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"HBoxView","box_style":"","children":["IPY_MODEL_4f16c40cea8b4f5890d36a17cc525cac","IPY_MODEL_3c42a4d930324bd88406ae5388ddeb0a","IPY_MODEL_0962f908e5ac479d9ac335cb7fb1d3bc"],"layout":"IPY_MODEL_bda4a8aa7b894945be5c9e33fb15a431","tabbable":null,"tooltip":null}},"c9ee3fe4ac904e4f838321673281b3d4":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"d1c458e4ae4644608d5096c26d093061":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"HTMLView","description":"","description_allow_html":false,"layout":"IPY_MODEL_9d98642b7d27440788e99d1915949fc8","placeholder":"​","style":"IPY_MODEL_ee863cd54d4d4fabb5f616ec3e63f748","tabbable":null,"tooltip":null,"value":" 1000/1000 [00:00&lt;00:00, 1697.57it/s]"}},"d2a993f8a6964c4a81c829cedf79b5cd":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"d56634c72c7445c58808a1c8bd83387c":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"da97c3b36cd74cafb0a46f1ba8966fff":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"HTMLView","description":"","description_allow_html":false,"layout":"IPY_MODEL_1661914f8d204fc0b4cef9f0f5cd39a3","placeholder":"​","style":"IPY_MODEL_ba80dad4887445dca7aa63ebca2e3974","tabbable":null,"tooltip":null,"value":" 1000/1000 [00:00&lt;00:00, 984.02it/s]"}},"e4fd4829079644148b0a2dd17b5efba6":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"FloatProgressModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"FloatProgressModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"ProgressView","bar_style":"success","description":"","description_allow_html":false,"layout":"IPY_MODEL_9dd589fcc9ea45ca8cf36a4716ea632d","max":1000,"min":0,"orientation":"horizontal","style":"IPY_MODEL_e6a437b6eea94b6ca0205463a1447f86","tabbable":null,"tooltip":null,"value":1000}},"e66faca9c6a34064801a112eb58cf80f":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"HTMLView","description":"","description_allow_html":false,"layout":"IPY_MODEL_b913916eee934b66940d06a8e48457b6","placeholder":"​","style":"IPY_MODEL_a6451f818dc048aa842b021e8e94a5ad","tabbable":null,"tooltip":null,"value":"100%"}},"e6742189ef95428ba32b4f3c017802c7":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"ProgressStyleModel","state":{"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"ProgressStyleModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"StyleView","bar_color":null,"description_width":""}},"e6a437b6eea94b6ca0205463a1447f86":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"ProgressStyleModel","state":{"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"ProgressStyleModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"StyleView","bar_color":null,"description_width":""}},"e9a4b7f06616455784758576ea78ca50":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLStyleModel","state":{"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLStyleModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"StyleView","background":null,"description_width":"","font_size":null,"text_color":null}},"ee863cd54d4d4fabb5f616ec3e63f748":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLStyleModel","state":{"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLStyleModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"StyleView","background":null,"description_width":"","font_size":null,"text_color":null}},"f0adcdd3da4847b18e4bcdc20a845078":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"f2a2496263bb4b9dacbfabaf91f5d9a2":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLStyleModel","state":{"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLStyleModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"StyleView","background":null,"description_width":"","font_size":null,"text_color":null}},"f61f94b740a54a48b61f483eb9300723":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"HTMLView","description":"","description_allow_html":false,"layout":"IPY_MODEL_aeb31422aa1046728e09396a8bd29f91","placeholder":"​","style":"IPY_MODEL_05924aeff1f54bf58cafc79de6f4cd1c","tabbable":null,"tooltip":null,"value":"100%"}},"f899e84351a147edbd2be712c214197b":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}},"fa391050a9914997b77bb38b97d756e5":{"model_module":"@jupyter-widgets/controls","model_module_version":"2.0.0","model_name":"HTMLModel","state":{"_dom_classes":[],"_model_module":"@jupyter-widgets/controls","_model_module_version":"2.0.0","_model_name":"HTMLModel","_view_count":null,"_view_module":"@jupyter-widgets/controls","_view_module_version":"2.0.0","_view_name":"HTMLView","description":"","description_allow_html":false,"layout":"IPY_MODEL_d56634c72c7445c58808a1c8bd83387c","placeholder":"​","style":"IPY_MODEL_0554d93f7dfc4c33b270fed6a8c731b1","tabbable":null,"tooltip":null,"value":"100%"}},"fbdcd143a2d8422b854acebbb0836f4d":{"model_module":"@jupyter-widgets/base","model_module_version":"2.0.0","model_name":"LayoutModel","state":{"_model_module":"@jupyter-widgets/base","_model_module_version":"2.0.0","_model_name":"LayoutModel","_view_count":null,"_view_module":"@jupyter-widgets/base","_view_module_version":"2.0.0","_view_name":"LayoutView","align_content":null,"align_items":null,"align_self":null,"border_bottom":null,"border_left":null,"border_right":null,"border_top":null,"bottom":null,"display":null,"flex":null,"flex_flow":null,"grid_area":null,"grid_auto_columns":null,"grid_auto_flow":null,"grid_auto_rows":null,"grid_column":null,"grid_gap":null,"grid_row":null,"grid_template_areas":null,"grid_template_columns":null,"grid_template_rows":null,"height":null,"justify_content":null,"justify_items":null,"left":null,"margin":null,"max_height":null,"max_width":null,"min_height":null,"min_width":null,"object_fit":null,"object_position":null,"order":null,"overflow":null,"padding":null,"right":null,"top":null,"visibility":null,"width":null}}},"version_major":2,"version_minor":0}
</script>
