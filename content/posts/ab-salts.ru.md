---
title: 'Соли и слои: как запускать несколько A/B-тестов одновременно'
author: "Никита Подложный"
summary: >-
  Как разбиение трафика через MD5 с солями и системой слоёв позволяет
  запускать десятки ортогональных экспериментов без конфликтов
date: '2022-09-13'
format:
  hugo-md:
    output-file: ab-salts.md
    html-math-method: katex
    code-fold: true
jupyter: python3
execute:
  enabled: true
  cache: true
tags:
  - ab-testing
  - traffic-splitting
  - experimentation-platform
categories:
  - posts
---


## Введение

В зрелом продукте одновременно идут десятки A/B-тестов.
Каждый пользователь может участвовать сразу в нескольких экспериментах — разные фичи, разные страницы, разные флоу.
Если этим не управлять, эксперименты начинают влиять друг на друга и портят результаты: пользователь, попавший в тестовую группу эксперимента A и в тестовую группу эксперимента B, увидит оба изменения сразу, и чисто приписать наблюдаемый эффект одному из них уже не получится.

Стандартное решение — **система слоёв** и **хеширование с солью** для распределения трафика.
В этом посте разберём, как это устроено, — от простого разбиения для одного эксперимента до архитектуры с тремя солями, которая поддерживает эксклюзивный трафик, переиспользуемые слоты и параллельные эксперименты без конфликтов.

## Базовое разбиение трафика

Самый простой подход: захешировать ID пользователя вместе с солью и взять остаток от деления на 2.

``` python
import hashlib

def assign_group(visitor_id: str, salt: str) -> str:
    digest = int(hashlib.md5((visitor_id + salt).encode()).hexdigest(), 16)
    return 'test' if digest % 2 == 1 else 'control'
```

При большом трафике два эксперимента с **разными солями** **ортогональны**: каждая группа эксперимента A примерно наполовину состоит из тестовых и наполовину из контрольных пользователей эксперимента B.
Ни один эксперимент не смещает другой.

На практике, чтобы распределять трафик точнее, его делят на $2^{16} = 65536$ слотов:

<details class="code-fold">
<summary>Базовое распределение трафика через MD5</summary>

``` python
import hashlib
import numpy as np


SLOTS = 2 ** 16  # 65 536


def get_slot(visitor_id: str, salt: str) -> int:
    digest = int(hashlib.md5((visitor_id + salt).encode()).hexdigest(), 16)
    return digest % SLOTS


# Verify orthogonality: two experiments with different salts
np.random.seed(42)
users = [str(i) for i in range(10_000)]

slots_a = np.array([get_slot(u, 'experiment_A') for u in users])
slots_b = np.array([get_slot(u, 'experiment_B') for u in users])

in_test_a = slots_a < SLOTS // 2
in_test_b = slots_b < SLOTS // 2

# Among test users of A, what fraction are also in test of B?
overlap = in_test_b[in_test_a].mean()
print(f'Fraction of test-A users also in test-B: {overlap:.3f}  (expected ≈ 0.500)')
```

</details>

    Fraction of test-A users also in test-B: 0.500  (expected ≈ 0.500)

## Проблема одной соли

Когда два конфликтующих эксперимента должны использовать **одну и ту же соль** (один пул трафика), пользователей разбивают один раз и делят между экспериментами:

``` python
group = md5(visitor_id + salt) % 65536
# Experiment 1 uses slots 0–16383
# Experiment 2 uses slots 16384–32767
```

Это работает, пока оба эксперимента запущены.
Проблема возникает, когда эксперимент 1 **заканчивается**: его слоты нельзя переиспользовать для нового эксперимента.
Пользователи, которые были в слотах 0--16383 во время эксперимента 1, — уже не свежая случайная выборка: на них уже «подействовал» эксперимент 1, и любой эффект последействия (carryover) загрязнит новый эксперимент.

## Решение с двумя солями

Добавим вторую соль (**соль перемешивания**, shuffle salt), чтобы заново рандомизировать пользователей внутри слота каждого эксперимента:

``` python
# First: which experiment does this user fall into?
which_exp = md5(visitor_id + layer_salt) % num_experiments

# Second: which group within that experiment?
is_test = md5(visitor_id + shuffle_salts[which_exp]) % 2 == 1
```

где `shuffle_salts` — массив солей, по одной на каждый эксперимент.

Когда эксперимент 0 заканчивается и в его слоте запускается новый, достаточно поменять только `shuffle_salts[0]`.
Пользователи в этом слоте рандомизируются с нуля — никакого последействия от предыдущего эксперимента.

<details class="code-fold">
<summary>Распределение с двумя солями и переиспользуемыми слотами</summary>

``` python
def assign_two_salt(
    visitor_id: str,
    layer_salt: str,
    shuffle_salts: list,
) -> tuple:
    n = len(shuffle_salts)
    which_exp = int(hashlib.md5((visitor_id + layer_salt).encode()).hexdigest(), 16) % n
    is_test = int(hashlib.md5((visitor_id + shuffle_salts[which_exp]).encode()).hexdigest(), 16) % 2 == 1
    return which_exp, 'test' if is_test else 'control'


shuffle_salts = ['salt_exp0_v1', 'salt_exp1_v1', 'salt_exp2_v1']
results = [assign_two_salt(u, 'layer_main', shuffle_salts) for u in users[:5]]
for u, (exp, grp) in zip(users[:5], results):
    print(f'User {u:>5} → experiment {exp}, group {grp}')
```

</details>

    User     0 → experiment 0, group test
    User     1 → experiment 0, group test
    User     2 → experiment 2, group test
    User     3 → experiment 2, group test
    User     4 → experiment 2, group control

## Архитектура с тремя солями: эксклюзивный трафик

Некоторым экспериментам нужен **эксклюзивный** трафик — пользователи, которые не участвуют ни в каком другом эксперименте.
Обычно это эксперименты, которые кардинально меняют опыт использования продукта и загрязнили бы любой параллельный тест.

Для этого нужна третья соль:

``` python
global_slot  = md5(visitor_id + global_salt)  % 65536
layer_slot   = md5(visitor_id + layer_salt)   % 65536
group_slot   = md5(visitor_id + experiment_salt) % 65536

# First 10% of global slots are exclusive (not in any other experiment)
in_exclusive = global_slot < 6553
```

Трёхуровневая иерархия:

1.  **Глобальная соль** — отделяет эксклюзивный пул от обычного.
2.  **Соль слоя** — распределяет неэксклюзивных пользователей по конкретным экспериментам внутри слоя.
3.  **Соль эксперимента** — рандомизирует распределение по группам (тест/контроль) внутри эксперимента.

<details class="code-fold">
<summary>Распределение с тремя солями и эксклюзивным пулом</summary>

``` python
EXCLUSIVE_THRESHOLD = int(0.10 * SLOTS)  # 10% exclusive


def assign_three_salt(
    visitor_id: str,
    global_salt: str,
    layer_salt: str,
    experiment_salt: str,
    exclusive_threshold: int = EXCLUSIVE_THRESHOLD,
) -> dict:
    def slot(vid, s):
        return int(hashlib.md5((vid + s).encode()).hexdigest(), 16) % SLOTS

    in_exclusive = slot(visitor_id, global_salt) < exclusive_threshold
    layer_group  = slot(visitor_id, layer_salt)
    is_test      = slot(visitor_id, experiment_salt) < SLOTS // 2

    return {
        'exclusive': in_exclusive,
        'layer_slot': layer_group,
        'group': 'test' if is_test else 'control',
    }


# Verify ~10% end up in exclusive pool
assignments = [assign_three_salt(u, 'global_salt_v1', 'layer_salt_v1', 'exp_salt_v1') for u in users]
exclusive_rate = np.mean([a['exclusive'] for a in assignments])
print(f'Fraction in exclusive pool: {exclusive_rate:.3f}  (target ≈ 0.100)')
```

</details>

    Fraction in exclusive pool: 0.106  (target ≈ 0.100)

## Заключение

Хеширование MD5 с солью — простой и детерминированный механизм распределения трафика, не требующий хранить состояние, который масштабируется на любое число одновременных экспериментов:

| Архитектура | Эксперименты | Переиспользуемые слоты | Эксклюзивный пул |
|----|----|----|----|
| Одна соль | Несколько (неконфликтующих) | Нет | Нет |
| Две соли (слой + перемешивание) | Несколько (можно конфликтующие) | Да | Нет |
| Три соли (глобальная + слой + эксперимент) | Несколько | Да | Да |

Ключевой инвариант: **пока соли различны и выбраны независимо, эксперименты ортогональны** — то, куда пользователь попал в одном эксперименте, не зависит от того, куда он попал в любом другом.
Это позволяет делать надёжные причинно-следственные выводы, даже когда один и тот же пользователь участвует во многих параллельных экспериментах.
