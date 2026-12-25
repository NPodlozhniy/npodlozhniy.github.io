---
title: 'CUPED: снижаем дисперсию метрики с помощью данных до эксперимента'
author: "Никита Подложный"
summary: >-
  Как CUPED использует ковариаты из периода до эксперимента, чтобы срезать
  дисперсию метрики и повысить чувствительность A/B-тестов, — со строгим
  доказательством того, что работает, а что незаметно ломается
date: '2024-04-18'
format:
  hugo-md:
    output-file: cuped.md
    html-math-method: katex
    code-fold: true
jupyter: python3
execute:
  enabled: false
  cache: true
tags:
  - ab-testing
  - cuped
  - variance-reduction
  - statistics
categories:
  - posts
---


## Введение

В HomeBuddy мы проводим A/B-тесты на метриках конверсии и вовлечённости, у которых высокая естественная дисперсия.
Высокая дисперсия означает, что для обнаружения того же эффекта нужно больше пользователей — или, что то же самое, мы можем пропустить реальное улучшение, потому что его заглушит шум.

**CUPED** (Controlled-experiment Using Pre-Experiment Data) — метод снижения дисперсии, предложенный в Microsoft Research. Он использует корреляцию между поведением пользователя до эксперимента и его метрикой во время эксперимента.
Вычитая из метрики отмасштабированную ковариату из периода до эксперимента, CUPED может срезать дисперсию на 50–90%, то есть фактически удвоить или утроить чувствительность теста без дополнительного трафика.

### Что понадобится

Python 3.11.4 с NumPy, SciPy, pandas и statsmodels.

## Теория

Пусть $Y$ — метрика в эксперименте, а $X$ — ковариата, на которую воздействие не влияет (например, та же метрика, измеренная до начала эксперимента).
Определим метрику с поправкой CUPED:

$$ Y_{\text{CUPED}} = Y - \theta(X - \mathbb{E}X) $$

Посчитаем моменты:

$$ \mathbb{E}[Y_{\text{CUPED}}] = \mathbb{E}[Y] - \theta \underbrace{\mathbb{E}[X - \mathbb{E}X]}_{=0} = \mathbb{E}[Y] $$

$$ \mathbb{D}[Y_{\text{CUPED}}] = \mathbb{D}[Y] + \theta^2 \mathbb{D}[X] - 2\theta \operatorname{cov}(Y, X) $$

Матожидание сохраняется. А дисперсию можно уменьшить, подобрав $\theta$ так, чтобы минимизировать $\mathbb{D}[Y_{\text{CUPED}}]$:

$$ \frac{\partial}{\partial \theta}\mathbb{D}[Y_{\text{CUPED}}] = 2\theta\mathbb{D}[X] - 2\operatorname{cov}(Y, X) = 0 \implies \theta^* = \frac{\operatorname{cov}(Y, X)}{\mathbb{D}[X]} $$

Подставляем обратно:

$$ \mathbb{D}[Y_{\text{CUPED}}] = \mathbb{D}[Y]\left(1 - \rho^2_{XY}\right) $$

где $\rho_{XY}$ — корреляция Пирсона между $X$ и $Y$.
При $\rho = 0.9$ дисперсия падает на 81%. При $\rho = 0$ CUPED ничего не даёт (и применять его не стоит).

**Ключевые ограничения:**

1.  Воздействие не должно влиять на ковариату $X$ — идеально подходят данные до эксперимента.
2.  $\theta$ нужно оценивать **на объединённой выборке** (тест + контроль), а не на каждой группе отдельно.
3.  В двухвыборочном тесте $\mathbb{E}X$ — это общее среднее по обеим группам, а не среднее по каждой группе.

<details class="code-fold">
<summary>Генерация синтетических данных с коррелированными метриками «до» и «после»</summary>

``` python
def lognorm():
    return sts.lognorm(s=1, loc=100)


def generate_samples(distribution, n_users=100, n_days=1, seed=0):
    """
    Generate a dataset with historical (past) and experimental (future) periods.
    Past and future metrics are correlated: future = past + small noise.
    """
    np.random.seed(seed)

    def encoder(x):
        uid = hashlib.md5(str(x).encode()).hexdigest()
        test_flg = int(uid, 16) % 2  # deterministic split by user id
        return (uid, 'test' if test_flg else 'control')

    df = pd.DataFrame(
        list(map(
            encoder,
            np.array([[u] * (2 * n_days) for u in range(2 * n_users)]).ravel()
        )),
        columns=['user_id', 'group'],
    )
    df['date'] = pd.to_datetime(
        [datetime.date.today() - datetime.timedelta(days=x) for x in range(2 * n_days)] * 2 * n_users
    )
    df['history'] = np.where(
        df['date'] > pd.Timestamp(datetime.date.today() - datetime.timedelta(days=n_days)),
        'future', 'past'
    )
    future_metric = distribution.rvs(size=n_days * n_users * 2)
    past_metric = future_metric + sts.norm.rvs(loc=0, scale=1, size=len(future_metric))

    df = df.sort_values(by=['date', 'user_id'], ascending=True)
    df['metric'] = np.hstack((past_metric, future_metric))
    return df.reset_index(drop=True)


rv = lognorm()
EV = rv.mean()  # true population mean ≈ 101.6
df = generate_samples(rv)
user_level = df.groupby(['group', 'history', 'user_id'])[['metric']].mean().reset_index()
print(f'Shape: {df.shape}, EV ≈ {EV:.2f}')
user_level.sample(3)
```

</details>

    Shape: (400, 5), EV ≈ 101.65

|     | group   | history | user_id                          | metric     |
|-----|---------|---------|----------------------------------|------------|
| 383 | test    | past    | cfecdb276f634854f3ef915e2e980c31 | 100.277948 |
| 39  | control | future  | 54229abfcfa5649e7003b83dd4755294 | 100.195891 |
| 324 | test    | past    | 43ec517d68b6edd3015b3edc9a11367b | 101.306146 |

## Функции для T-теста

Нам понадобятся два критерия: **одновыборочный T-тест** (когда одна группа сравнивается с известным средним) и **T-тест Уэлча** (для двух независимых групп с потенциально разными дисперсиями).

<details class="code-fold">
<summary>Реализация одновыборочного T-теста и T-теста Уэлча</summary>

``` python
def one_samp_t_test(X, mu0, alpha=0.05):
    mu = np.mean(X) - mu0
    sigma = np.sqrt(np.var(X, ddof=1) / len(X))
    t = mu / sigma
    T = sts.t(df=len(X) - 1)
    return {'pvalue': 2 * min(T.sf(t), T.cdf(t))}


def welch_t_test(X, Y, alpha=0.05):
    vx = np.var(X, ddof=1) / len(X)
    vy = np.var(Y, ddof=1) / len(Y)
    mu = np.mean(X) - np.mean(Y)
    sigma = np.sqrt(vx + vy)
    t = mu / sigma
    nu = int((vx + vy)**2 / (vx**2 / (len(X) - 1) + vy**2 / (len(Y) - 1)))
    T = sts.t(df=nu)
    return {'pvalue': 2 * min(T.sf(t), T.cdf(t))}
```

</details>

## Двухвыборочный CUPED

В обычном A/B-тесте с тестовой группой $T$ и контрольной группой $C$ определим:

$$ T_{\text{CUPED}} = T - \theta A, \quad C_{\text{CUPED}} = C - \theta B $$

где $A$ и $B$ — ковариаты до эксперимента для теста и контроля соответственно, причём $\mathbb{E}A = \mathbb{E}B$ (они взяты из одного и того же распределения до эксперимента).

Оптимальное $\theta$, минимизирующее дисперсию разности $T_{\text{CUPED}} - C_{\text{CUPED}}$:

$$ \theta^* = \frac{\text{cov}(T, A) + \text{cov}(C, B)}{\mathbb{D}[A] + \mathbb{D}[B]} $$

Итоговое снижение дисперсии:

$$ \mathbb{D}[T_{\text{CUPED}} - C_{\text{CUPED}}] = \left(1 - \rho^2\right)\mathbb{D}[T - C], \quad \rho = \text{corr}(T - C, A - B) $$

<details class="code-fold">
<summary>Реализация двухвыборочного CUPED</summary>

``` python
def two_samples_cuped(test_target, control_target, test_cov, control_cov):
    theta = (
        np.cov(test_target, test_cov)[0, 1] + np.cov(control_target, control_cov)[0, 1]
    ) / (np.var(test_cov) + np.var(control_cov))
    return test_target - theta * test_cov, control_target - theta * control_cov


def apply_two_samples_cuped(user_df, cuped, ids='user_id', date='history', metric='metric'):
    data = user_df.sort_values(by=[date, ids], ascending=True)
    ft = data[(data.group == 'test')    & (data.history == 'future')][metric].values
    fc = data[(data.group == 'control') & (data.history == 'future')][metric].values
    pt = data[(data.group == 'test')    & (data.history == 'past')][metric].values
    pc = data[(data.group == 'control') & (data.history == 'past')][metric].values

    data = data.copy()
    data['cuped_metric'] = np.nan
    tc, cc = cuped(ft, fc, pt, pc)
    data.loc[(data.group == 'test')    & (data.history == 'future'), 'cuped_metric'] = tc
    data.loc[(data.group == 'control') & (data.history == 'future'), 'cuped_metric'] = cc
    return data.dropna().reset_index(drop=True)


df_cuped = apply_two_samples_cuped(user_level, two_samples_cuped)

orig_var  = df_cuped['metric'].var()
cuped_var = df_cuped['cuped_metric'].var()
print(f'Original variance:  {orig_var:.2f}')
print(f'CUPED variance:     {cuped_var:.2f}')
print(f'Reduction factor:   {orig_var / cuped_var:.1f}×')
```

</details>

    Original variance:  4.01
    CUPED variance:     0.69
    Reduction factor:   5.8×

## Корректность: AA-тест

Прежде чем измерять прирост мощности, убедимся, что критерий правильно откалиброван: в AA-тесте (реального эффекта нет) доля ложноположительных результатов (FPR) должна оставаться на уровне $\alpha$.

Заодно проверим частую ошибку — вычитание среднего ковариаты **по каждой группе** вместо **общего** среднего. Это ломает предположение о равенстве матожиданий и резко раздувает FPR.

<details class="code-fold">
<summary>AA-тест: правильное и неправильное центрирование</summary>

``` python
def two_samples_cuped_demeaned(test_target, control_target, test_cov, control_cov):
    """Correct: subtract the POOLED covariate mean."""
    theta = (
        np.cov(test_target, test_cov)[0, 1] + np.cov(control_target, control_cov)[0, 1]
    ) / (np.var(test_cov) + np.var(control_cov))
    pooled_mean = np.hstack((test_cov, control_cov)).mean()
    return (test_target - theta * (test_cov - pooled_mean),
            control_target - theta * (control_cov - pooled_mean))


def two_samples_cuped_incorrect(test_target, control_target, test_cov, control_cov):
    """Incorrect: subtract per-group mean — inflates FPR."""
    theta = (
        np.cov(test_target, test_cov)[0, 1] + np.cov(control_target, control_cov)[0, 1]
    ) / (np.var(test_cov) + np.var(control_cov))
    return (test_target - theta * (test_cov - test_cov.mean()),
            control_target - theta * (control_cov - control_cov.mean()))


def simulate(procedure, n_tests=500, alpha=0.05, mode='AA'):
    n_err = 0
    for i in range(n_tests):
        d = generate_samples(lognorm(), seed=8 * i)
        ul = d.groupby(['group', 'history', 'user_id'])[['metric']].mean().reset_index()
        if mode == 'AB':
            ul['metric'] = ul.apply(
                lambda r: 1.01 * r.metric if r.group == 'test' and r.history == 'future' else r.metric,
                axis=1)
        dc = ul.pipe(apply_two_samples_cuped, cuped=procedure)
        p = welch_t_test(
            dc.loc[dc.group == 'test',    'cuped_metric'],
            dc.loc[dc.group == 'control', 'cuped_metric'],
        )['pvalue']
        if p < alpha:
            n_err += 1
    lo, hi = proportion_confint(n_err, n_tests, alpha=0.05, method='wilson')
    return f'{n_err / n_tests:.3f}  95% CI [{lo:.3f}, {hi:.3f}]'


print('AA FPR — correct (pooled mean):  ', simulate(two_samples_cuped_demeaned))
print('AA FPR — correct (no demeaning): ', simulate(two_samples_cuped))
print('AA FPR — incorrect (per-group):  ', simulate(two_samples_cuped_incorrect))
```

</details>

    AA FPR — correct (pooled mean):   0.058  95% CI [0.041, 0.082]
    AA FPR — correct (no demeaning):  0.058  95% CI [0.041, 0.082]
    AA FPR — incorrect (per-group):   0.406  95% CI [0.364, 0.450]

Неправильное центрирование по группам раздувает FPR до ~40% — катастрофический провал, который без подобной симуляции было бы трудно заметить.
Оба варианта — без центрирования и с центрированием на общее среднее — держат FPR на уровне 5.8% с 95% доверительным интервалом [4.1%, 8.2%], который накрывает номинальные 5%.

## Прирост мощности

Теперь измерим, насколько вырастает мощность при истинном эффекте в 1%.

<details class="code-fold">
<summary>Сравнение мощности: без CUPED и с CUPED</summary>

``` python
def no_cuped(test_target, control_target, test_cov, control_cov):
    return test_target, control_target


print('Power (1% effect) — no CUPED: ', simulate(no_cuped, mode='AB'))
print('Power (1% effect) — CUPED:    ', simulate(two_samples_cuped, mode='AB'))
```

</details>

    Power (1% effect) — no CUPED:  0.932  95% CI [0.906, 0.951]
    Power (1% effect) — CUPED:     1.000  95% CI [0.992, 1.000]

CUPED поднимает мощность с 93% до 100% на тех же ~100 пользователях в группе: эффект в 1%, который обычный T-тест пропускает в 7% запусков, с CUPED не пропускается ни разу.

## Заключение

CUPED — один из самых выгодных методов снижения дисперсии:

- **Без дополнительного трафика** — он использует данные, которые у вас уже есть (историю до эксперимента).
- **Большой выигрыш** — при высокой корреляции «до» и «после» ($\rho \approx 0.9$) дисперсия падает на ~81%.
- **Без смещения** — матожидание метрики сохраняется в точности.
- **Легко реализовать** — нужны всего три статистики по группе: ковариация, дисперсия ковариаты и средние.

**Критичная деталь реализации:** $\theta$ оценивается по обеим группам вместе, а вычитать нужно **общее** среднее ковариаты до эксперимента, а не среднее по группе. Вычитание средних по группам незаметно раздувает долю ложноположительных результатов с 5% до ~40%.

**Альтернативы** на случай, когда данных до эксперимента нет или CUPED даёт мало:

- **Стратификация** — рандомизация внутри страт вместо полностью случайного разбиения, что уменьшает дисбаланс групп.
- **Вычитание предсказания** — обобщает CUPED с одной ковариаты на полноценную регрессионную модель; полезно, когда доступно много признаков из периода до эксперимента.

## Источники

1.  Deng, A. et al. (2013). [Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data](https://www.exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf) — оригинальная статья о CUPED.
2.  [Booking.com: как CUPED повышает мощность онлайн-экспериментов](https://booking.ai/how-booking-com-increases-the-power-of-online-experiments-with-cuped-995d186fff1d)
3.  [Авито: методы снижения дисперсии — часть 1](https://habr.com/ru/companies/avito/articles/571094/), [часть 2](https://habr.com/ru/companies/avito/articles/571096/)
4.  [Методы снижения дисперсии — доклад на конференции](https://www.youtube.com/watch?v=pZpUM08mv-E&t=1692s)
