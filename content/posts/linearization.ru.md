---
title: 'Линеаризация: превращаем ratio-метрики в пользовательские'
author: "Никита Подложный"
summary: >-
  Простое алгебраическое преобразование, которое превращает ratio-метрики в
  независимые значения на пользователя, — и к ним сразу применимы T-тест и
  методы повышения чувствительности
date: '2024-10-01'
format:
  hugo-md:
    output-file: linearization.md
    html-math-method: katex
    code-fold: true
jupyter: python3
execute:
  enabled: true
  cache: true
tags:
  - ab-testing
  - ratio-metrics
  - variance-reduction
  - statistics
categories:
  - posts
---


## Введение

В HomeBuddy мы отслеживаем много **ratio-метрик**: средняя длительность сессии, число страниц за визит, выручка на заказ.
У всех у них одинаковая структура — в числителе сумма событий, в знаменателе число сессий (или пользователей), и оба значения у каждого пользователя свои.

$$\mathcal{R} = \frac{\sum_{u \in A} X(u)}{\sum_{u \in A} Y(u)}$$

Проблема в том, что $\mathcal{R}$ — **не** простое среднее независимых наблюдений.
Каждый пользователь $u$ вносит в знаменатель $Y(u)$ наблюдений, и строки оказываются зависимыми.
Если в лоб применить T-тест к сырым строкам, p-value получатся некорректными.
Если же свернуть данные до среднего на пользователя, теряются веса: пользователь со 100 сессиями весит столько же, сколько пользователь с одной, и это искажает оценку, а иногда даже меняет направление теста на противоположное.

**Линеаризация** решает задачу изящным алгебраическим трюком: она даёт **одно число на пользователя**, среднее которого совпадает с $\mathcal{R}$ с точностью до небольшого смещения (α оценивается только по контролю) и которое полностью совместимо со стандартным T-тестом и методами повышения чувствительности.

## Четыре подхода к ratio-метрикам

| Подход | Описание | Проблема |
|:-----------------------|:-----------------------|:-----------------------|
| **Наивное среднее по пользователям** | Среднее из средних по пользователям | Искажает веса; направление теста может смениться на противоположное |
| **Бутстрап** | Ресэмплинг статистики-отношения | Дорого считать на больших объёмах |
| **Дельта-метод** | Асимптотическая дисперсия для X/Y | Нужны 3 агрегата на пользователя; см. [отдельный пост](../delta-method) |
| **Линеаризация** | Одно число на пользователя через разложение Тейлора | Просто; открывает все пользовательские методы |

## Теория

### Разложение Тейлора

Разложим $\mathcal{R}(X, Y)$ в окрестности средних контрольной группы $(\mu_X, \mu_Y)$ до первого порядка:

$$\mathcal{R}(X, Y) \approx \frac{\mu_X}{\mu_Y} + \frac{1}{\mu_Y}(X - \mu_X) - \frac{\mu_X}{\mu_Y^2}(Y - \mu_Y)$$

$$= \frac{1}{\mu_Y}\left(X - \frac{\mu_X}{\mu_Y}\cdot Y\right) + const$$

Обозначив $\alpha = \mu_X / \mu_Y = \mathcal{R}_{control}$ (отношение в контрольной группе), получаем **линеаризованную метрику** для пользователя:

$$L(u) = X(u) - \alpha \cdot Y(u)$$

Значения $\{L(u)\}$ по пользователям независимы и одинаково распределены — можно сразу применять T-тест.

### Почему это работает

Среднее $L$ по группе удовлетворяет равенству:

$$\overline{L_A} = \overline{X_A} - \alpha \cdot \overline{Y_A} = \overline{Y_A}\left(\mathcal{R}_A - \alpha\right)$$

Так как $\overline{Y_A} > 0$, знак $\overline{L_A}$ совпадает со знаком $(\mathcal{R}_A - \alpha)$.
Значит, T-тест на $L$ отвергает нулевую гипотезу тогда, когда $\mathcal{R}_{test} \neq \mathcal{R}_{control}$, — ровно то, что нам нужно.

Параметр $\alpha$ оцениваем по контрольной группе:

$$\hat\alpha = \frac{\sum_{u \in control} X(u)}{\sum_{u \in control} Y(u)}$$

## Реализация

<details class="code-fold">
<summary>Функция линеаризации</summary>

``` python
def linearization(control: list[list], test: list[list]) -> tuple[list, list]:
    """
    Convert ratio-metric observations into linearized per-user scalars.

    Parameters
    ----------
    control, test : list of lists, one inner list per user with all their observations

    Returns
    -------
    (linearized_control, linearized_test) ” one scalar per user, T-test compatible
    """
    total_x = sum(sum(row) for row in control)
    total_y = sum(len(row) for row in control)
    alpha = total_x / total_y  # control ratio estimate

    linearized_control = [sum(row) - len(row) * alpha for row in control]
    linearized_test    = [sum(row) - len(row) * alpha for row in test]
    return linearized_control, linearized_test
```

</details>

## Синтетические данные

Симулируем A/B-тест, в котором у каждого пользователя есть устойчивая «индивидуальность», связывающая все его сессии, — именно из-за этого свойства тесты на уровне строк для ratio-метрик некорректны.
Для сравнения p-value на одном прогоне тестовая группа получает прирост ratio-метрики в 5%.

<details class="code-fold">
<summary>Генерация данных</summary>

``` python
def generate_samples(n_users, n_samples, seed=0, effect=0.0):
    np.random.seed(seed)

    # User-level quality — each user has a fixed base that correlates all their sessions
    user_quality = np.random.lognormal(0, 1, n_users)

    def encoder(x):
        uid = hashlib.md5(str(x).encode()).hexdigest()
        # deterministic group split via MD5 (avoids Python hash randomisation)
        test_flg = int(uid, 16) % 2
        return (uid, 'test' if test_flg else 'control', float(user_quality[x]))

    rows = list(map(encoder, np.random.randint(0, n_users, 2 * n_samples)))
    df = pd.DataFrame(rows, columns=['user_id', 'group', 'user_quality'])

    # Row metric = user quality * session noise (creates within-user correlation)
    row_noise = sts.lognorm.rvs(0.5, size=2 * n_samples)
    metric = df['user_quality'].values * row_noise * 100

    is_test = (df['group'] == 'test').values
    metric[is_test] *= (1 + effect)
    return df[['user_id', 'group']].assign(metric=metric)


df = generate_samples(100, 10000, effect=0.05)

# Build per-user observation lists
grouped = df.groupby(['group', 'user_id'])['metric'].apply(list)
control_obs = [grouped['control'][uid] for uid in grouped['control'].index]
test_obs    = [grouped['test'][uid]    for uid in grouped['test'].index]

print(f'Control users: {len(control_obs)}, test users: {len(test_obs)}')
print(f'Avg obs per control user: {np.mean([len(r) for r in control_obs]):.1f}')
```

</details>

    Control users: 48, test users: 52
    Avg obs per control user: 200.2

<details class="code-fold">
<summary>Применяем линеаризацию и сравниваем подходы</summary>

``` python
lin_control, lin_test = linearization(control_obs, test_obs)

# Naive: row-level T-test (incorrect)
ctrl_rows = df[df.group == 'control'].metric.values
test_rows = df[df.group == 'test'].metric.values
_, p_naive = sts.ttest_ind(test_rows, ctrl_rows)

# Per-user average T-test (biased weighting)
ctrl_avg = [np.mean(r) for r in control_obs]
test_avg = [np.mean(r) for r in test_obs]
_, p_avg = sts.ttest_ind(test_avg, ctrl_avg)

# Linearization T-test (correct)
_, p_lin = sts.ttest_ind(lin_test, lin_control)

print(f'Row-level T-test p-value:      {p_naive:.4f}')
print(f'Per-user average p-value:      {p_avg:.4f}')
print(f'Linearization p-value:         {p_lin:.4f}')
```

</details>

    Row-level T-test p-value:      0.0000
    Per-user average p-value:      0.0715
    Linearization p-value:         0.0635

## Корректность и мощность

Симуляция на 500 AA-тестах (без эффекта) подтверждает, что T-тест на линеаризованной метрике держит FPR на уровне $\alpha = 5\%$, а подход на уровне строк из-за корреляции внутри пользователя раздувает его до ~88%.
Следующий за ним A/B-тест с эффектом 50% проверяет настоящую мощность — уже при контролируемом FPR.

<details class="code-fold">
<summary>Симуляция AA / AB</summary>

``` python
def simulate(effect=0.0, n_tests=500, alpha=0.05):
    row_fp, avg_fp, lin_fp = 0, 0, 0
    for i in range(n_tests):
        d = generate_samples(100, 10000, seed=i, effect=effect)
        g = d.groupby(['group', 'user_id'])['metric'].apply(list)
        ctrl = [g['control'][u] for u in g['control'].index]
        tst  = [g['test'][u]    for u in g['test'].index]

        ctrl_rows = d[d.group == 'control'].metric.values
        test_rows = d[d.group == 'test'].metric.values

        _, p1 = sts.ttest_ind(test_rows, ctrl_rows)
        _, p2 = sts.ttest_ind([np.mean(r) for r in tst], [np.mean(r) for r in ctrl])
        lc, lt = linearization(ctrl, tst)
        _, p3 = sts.ttest_ind(lt, lc)

        if p1 < alpha: row_fp += 1
        if p2 < alpha: avg_fp += 1
        if p3 < alpha: lin_fp += 1

    def ci(n): 
        lo, hi = proportion_confint(n, n_tests, alpha=0.05, method='wilson')
        return f'{n/n_tests:.3f} [{lo:.3f},{hi:.3f}]'

    label = 'AA FPR' if effect == 0 else f'AB power ({effect:.0%} effect)'
    print(f'{label}')
    print(f'  Row-level:      {ci(row_fp)}')
    print(f'  Per-user avg:   {ci(avg_fp)}')
    print(f'  Linearization:  {ci(lin_fp)}')
    print()


simulate(effect=0.0)
simulate(effect=0.50)
```

</details>

    AA FPR
      Row-level:      0.884 [0.853,0.909]
      Per-user avg:   0.036 [0.023,0.056]
      Linearization:  0.038 [0.024,0.059]

    AB power (50% effect)
      Row-level:      0.972 [0.954,0.983]
      Per-user avg:   0.370 [0.329,0.413]
      Linearization:  0.378 [0.337,0.421]

## Линеаризация и дельта-метод

И линеаризация, и [дельта-метод](../delta-method) решают задачу ratio-метрик, но по-разному и с разным результатом:

|  | Линеаризация | Дельта-метод |
|:-----------------------|:-----------------------|:-----------------------|
| **Результат** | Одно число на пользователя (готово для T-теста) | Асимптотический доверительный интервал |
| **Снижение дисперсии** | Да — CUPED можно применить к линеаризованной метрике | Напрямую нет |
| **Смещение** | Небольшое: α оценивается только по контролю | Асимптотически несмещённый |
| **Бакетирование/CUPED** | Да | Нет |
| **Удобство в SQL** | Очень высокое | Очень высокое |

Главное преимущество линеаризации: получив по числу на пользователя, можно применять **любой** пользовательский метод — CUPED, бакетирование, стратификацию.
Дельта-метод сразу даёт доверительный интервал, но на этом всё.

## Заключение

Линеаризация — лёгкое преобразование, которое открывает для ratio-метрик весь арсенал пользовательских методов A/B-тестирования.
Формула умещается в одну строку: `L(u) = X(u) - alpha * Y(u)`, где `alpha` — отношение в контрольной группе.

Практические замечания:
- Оценивайте $\alpha$ **только по контрольной группе** — если брать и тестовые данные, появляется циклическая зависимость.
- В контрольной группе линеаризованная метрика по построению имеет среднее $\approx 0$ — так и должно быть.
- Чтобы снизить дисперсию ещё сильнее, примените к линеаризованным значениям [CUPED](../cuped) или [бакетирование](../bucketing).

## Источники

1.  Deng, A. et al. (2018). [Applying the Delta Method in Metric Analytics](https://arxiv.org/pdf/1803.06336.pdf)
2.  [Видео: повышение чувствительности ratio-метрик](https://www.youtube.com/watch?v=z8CqaOQgYcI&t=1204s) — в том числе трюк с перевзвешиванием через квадратный корень
3.  [Видео: преимущества линеаризации перед перевзвешиванием](https://www.youtube.com/watch?v=HpinAY5QfCo)
4.  Серия Авито о снижении дисперсии — [часть 1](https://habr.com/ru/companies/avito/articles/571094/), [часть 2](https://habr.com/ru/companies/avito/articles/571096/)
