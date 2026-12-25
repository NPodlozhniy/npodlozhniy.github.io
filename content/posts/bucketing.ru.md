---
title: 'Бакетирование: снижение дисперсии и более быстрые A/B-тесты'
author: "Никита Подложный"
summary: >-
  Как агрегация наблюдений по бакетам нормализует скошенные метрики, снижает
  дисперсию и сокращает вычисления — с вероятностным обоснованием выбора
  числа бакетов
date: '2022-08-16'
format:
  hugo-md:
    output-file: bucketing.md
    html-math-method: katex
    code-fold: true
jupyter: python3
execute:
  enabled: true
  cache: true
tags:
  - ab-testing
  - bucketing
  - variance-reduction
  - non-parametric
categories:
  - posts
---


<!--
<script src="https://cdn.jsdelivr.net/npm/requirejs@2.3.6/require.min.js" integrity="sha384-c9c+LnTbwQ3aujuU7ULEPVvgLs+Fn6fJUvIGTsuu1ZcCf11fiEubah0ttpca4ntM sha384-6V1/AdqZRWk1KAlWbKBlGhN7VG4iE/yAZcO6NZPMF8od0vukrvr0tg4qY6NSrItx" crossorigin="anonymous"></script>
<script src="https://cdn.jsdelivr.net/npm/jquery@3.5.1/dist/jquery.min.js" integrity="sha384-ZvpUoO/+PpLXR1lu4jmpXWu80pZlYUAfxl5NsBMWOEPSjUn/6Z/hRTt8+pR6L4N2" crossorigin="anonymous" data-relocate-top="true"></script>
<script type="application/javascript">define('jquery', [],function() {return window.jQuery;})</script>
-->


## Введение

В HomeBuddy мы работаем с метриками, которые измеряются на **уровне событий**, а сравниваются на **уровне пользователей**: у каждого пользователя могут быть десятки сессий, покупок или просмотров страниц.
Работать с миллионами сырых строк вычислительно дорого, а распределение сырой метрики обычно с тяжёлыми хвостами, из-за чего T-тест без достаточно большой выборки ненадёжен.

**Бакетирование** решает обе проблемы сразу: пользователей случайно разбивают на $b$ бакетов, а метрику агрегируют внутри каждого бакета.
Получившиеся $b$ значений на уровне бакетов по центральной предельной теореме распределены почти нормально, что позволяет применять T-тест на гораздо меньшем числе точек — и радикально сократить объём хранения и вычислений.

### Что понадобится

Python 3.11.4 с NumPy, SciPy, pandas и Plotly.

## Синтетические данные

Возьмём ту же логнормальную симуляцию, что и в посте про [дельта-метод](../delta-method): 1 000 уникальных пользователей, 10 000 строк на группу, метрика из $\mathrm{LogNormal}(3, 100)$.

<details class="code-fold">
<summary>Генерация данных</summary>

``` python
def generate_samples(n_users, n_samples, seed=0):
    np.random.seed(seed)

    def encoder(x):
        uid = hashlib.md5(str(x).encode()).hexdigest()
        test_flg = hash(str(x).encode()) % 2
        return (uid, 'test' if test_flg else 'control')

    df = pd.DataFrame(
        list(map(encoder, np.random.randint(0, n_users, 2 * n_samples))),
        columns=['user_id', 'group'],
    )
    return df.assign(metric=scipy.stats.lognorm.rvs(3, loc=100, size=2 * n_samples))


df = generate_samples(1000, 10000)
df.sample(3)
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

|       | user_id                          | group   | metric     |
|-------|----------------------------------|---------|------------|
| 2512  | f2fc990265c712c49d51a18a32b39f0c | control | 100.555829 |
| 19645 | 98d6f58ab0dafbb86b083a001561bb34 | test    | 100.458050 |
| 8912  | 07a96b1f61097ccb54be14d6a47439b0 | test    | 100.369466 |

</div>

## Бакетирование

Каждый пользователь детерминированно попадает в один из $b$ бакетов по остатку от деления хеша его ID на $b$.
Затем метрика **суммируется** внутри каждого бакета, и в каждой группе получается $b$ примерно нормально распределённых значений.

<details class="code-fold">
<summary>Функция бакетирования</summary>

``` python
def make_bucket(df, ids='user_id', groups='group', num_buck=100):
    return (
        df.assign(bucket=df.apply(lambda x: 1 + hash(x[ids]) % num_buck, axis=1))
        .groupby([groups, 'bucket'])
        .agg({'metric': 'sum'})
        .reset_index()
    )


bucketed = make_bucket(df)
bucketed.sample(3)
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

|     | group   | bucket | metric       |
|-----|---------|--------|--------------|
| 180 | test    | 83     | 18836.189558 |
| 2   | control | 3      | 35560.334840 |
| 169 | test    | 72     | 19833.689535 |

</div>

## Распределение до и после бакетирования

Сырая метрика распределена логнормально — с сильной правой асимметрией.
После разбиения на 100 бакетов суммы по бакетам распределены примерно нормально, что и оправдывает T-тест.

<details class="code-fold">
<summary>График сравнения распределений</summary>

``` python
import plotly.graph_objs as go
from plotly.subplots import make_subplots
from pathlib import Path


def find_git_repo(path=None):
    source = Path(path) if path else Path.cwd()
    for p in source.parents:
        if (p / '.git').is_dir():
            return p


fig = make_subplots(rows=2, cols=2,
    subplot_titles=('Raw Metric — Test', 'Raw Metric — Control',
                    'Bucket Sums — Test', 'Bucket Sums — Control'))

colors = {'test': '#636efa', 'control': '#EF553B'}
for col, grp in enumerate(['test', 'control'], start=1):
    fig.add_trace(go.Histogram(
        x=df[df.group == grp].metric.values, nbinsx=100,
        name=f'Raw {grp}', marker_color=colors[grp], showlegend=False), row=1, col=col)
    fig.add_trace(go.Histogram(
        x=bucketed[bucketed.group == grp].metric.values,
        name=f'Buckets {grp}', marker_color=colors[grp], showlegend=False), row=2, col=col)

fig.update_layout(
    title={'text': 'Bucketing: Raw vs Bucket-Sum Distribution', 'x': 0.5},
    template='plotly_dark', height=600)
fig.show()
```

</details>
{{< plotly obj=bucketing-distribution >}}

## Выбор числа бакетов

Критически важное ограничение: **пользователей должно быть существенно больше, чем бакетов**.
Если $n \approx b$, многие бакеты окажутся пустыми, и статистика потеряет смысл.

Пусть $P(n, b)$ — вероятность того, что в каждом из $b$ бакетов окажется хотя бы один из $n$ пользователей.
Если считать **благоприятные исходы** как расстановку $b-1$ перегородок по $n-1$ позициям, получаем $\binom{n-1}{b-1}$.
**Все исходы** (перегородки могут повторяться) дают $(n+1)^{b-1}$.
Следовательно:

$$ P(n, b) = \frac{\binom{n-1}{b-1}}{(n + 1)^{b - 1}} $$

Применяя формулу Стирлинга $n! \approx \sqrt{2\pi n}(n/e)^n$:

$$ P(n, b) \approx \frac{n!}{(n-b)!\cdot b! \cdot n^b} \xrightarrow{n \to \infty} 0 $$

Два особенно показательных режима:

- $b \sim n$: $P \sim 1/n^n \to 0$ (исчезающе малая вероятность)
- $b \sim n/2$: $P \sim \sqrt{2/(\pi n)}(4/n)^{n/2} \to 0$ (тоже ноль)

**Практическое эмпирическое правило:** держите $b \ll n$, обычно $b \leq n/10$.
При 1 000 пользователей используйте не больше 100 бакетов; при 10 000 пользователей разумно взять 200--500 бакетов.

<details class="code-fold">
<summary>Доля пустых бакетов в зависимости от их числа</summary>

``` python
n_users = df.user_id.nunique() // 2  # per group
print(f'Users per group: {n_users}')

for b in [10, 50, 100, 200, 500]:
    grp = df[df.group == 'test']
    bucketed_check = make_bucket(grp, num_buck=b)
    filled = bucketed_check.bucket.nunique()
    print(f'  {b:4d} buckets → {filled:4d} non-empty  ({100*(b-filled)/b:.1f}% empty)')
```

</details>

    Users per group: 500
        10 buckets →   10 non-empty  (0.0% empty)
        50 buckets →   50 non-empty  (0.0% empty)
       100 buckets →   99 non-empty  (1.0% empty)
       200 buckets →  185 non-empty  (7.5% empty)
       500 buckets →  320 non-empty  (36.0% empty)

## Заключение

Бакетирование — один из самых простых методов снижения дисперсии в A/B-тестировании:

- **Нормализует** распределение метрики, и T-тест становится корректным на гораздо меньшем числе точек.
- **Сокращает вычисления**: вместо миллионов строк вы сравниваете $b$ агрегатов по бакетам.
- **Легко распределяется**: номер бакета — это остаток от деления хеша, что тривиально параллелится в любом SQL- или Spark-запросе.

Главное ограничение — число бакетов: выбирайте $b$ значительно меньше числа пользователей в группе, чтобы не получить пустых бакетов, которые сместят тестовую статистику.
Для типичных размеров наших экспериментов в HomeBuddy 100--200 бакетов дают хороший баланс между качеством нормализации и статистической эффективностью.
