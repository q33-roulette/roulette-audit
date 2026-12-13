import numpy as np
import pandas as pd
from scipy import stats

RED = {1,3,5,7,9,12,14,16,18,19,21,23,25,27,30,32,34,36}
BLACK = {2,4,6,8,10,11,13,15,17,20,22,24,26,28,29,31,33,35}
SECTORS = {
    "1-12": set(range(1, 13)),
    "13-24": set(range(13, 25)),
    "25-36": set(range(25, 37)),
}
COLUMNS = {
    "1-я колонка": {n for n in range(1, 37) if n % 3 == 1},
    "2-я колонка": {n for n in range(1, 37) if n % 3 == 2},
    "3-я колонка": {n for n in range(1, 37) if n % 3 == 0},
}

STRATEGY_NAMES_RU = {
    "anti_last_even_odd": "Против последнего (чёт/нечёт)",
    "rarest_last_k": "Самое редкое число за 10",
    "martingale_even": "Мартингейл на чёт",
    "sector_last": "Сектор последнего числа",
    "sector_frequent_k": "Частый сектор за 10",
    "sector_rare_k": "Редкий сектор за 10",
    "color_anti_last": "Против последнего цвета",
    "color_frequent_k": "Частый цвет за 10",
    "zero_each_spin": "Ставка на зеро (0)",
    "column_last": "Колонка последнего числа",
}

EXPECTED_WINRATE = {
    "anti_last_even_odd": 48.6,
    "rarest_last_k": 2.7,
    "martingale_even": 48.6,
    "sector_last": 32.4,
    "sector_frequent_k": 32.4,
    "sector_rare_k": 32.4,
    "color_anti_last": 48.6,
    "color_frequent_k": 48.6,
    "zero_each_spin": 2.7,
    "column_last": 32.4,
}

def color_of(n):
    if n == 0:
        return "green"
    return "red" if n in RED else "black"

def sector_of(n):
    if n == 0:
        return "zero"
    for name, s in SECTORS.items():
        if n in s:
            return name
    return "unknown"

def column_of(n):
    if n == 0:
        return "zero"
    for name, s in COLUMNS.items():
        if n in s:
            return name
    return "unknown"

def uniformity_test(values):
    n = len(values)
    observed = np.bincount(values, minlength=37)
    expected = np.full(37, n / 37)
    chi2, p = stats.chisquare(observed, expected)
    return observed, chi2, p

def runs_test(values):
    med = np.median(values)
    binary = values > med
    runs = 1 + np.sum(binary[1:] != binary[:-1])
    n1 = np.sum(binary)
    n2 = len(binary) - n1
    if n1 == 0 or n2 == 0:
        return None, None
    mean = 2 * n1 * n2 / (n1 + n2) + 1
    var = (2 * n1 * n2 * (2 * n1 * n2 - n1 - n2)) / ((n1 + n2)**2 * (n1 + n2 - 1))
    z = (runs - mean) / np.sqrt(var)
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return z, p

def autocorrelation(values, max_lag=5):
    x = np.array(values, dtype=float)
    x = x - x.mean()
    ac = []
    for lag in range(1, max_lag + 1):
        if lag < len(x):
            ac.append(np.corrcoef(x[:-lag], x[lag:])[0, 1])
        else:
            ac.append(np.nan)
    return ac

def per_number_stats(values):
    """Z-score и p-value для каждого числа 0–36."""
    n = len(values)
    observed = np.bincount(values, minlength=37)
    p0 = 1 / 37
    expected = n * p0
    sd = np.sqrt(n * p0 * (1 - p0))
    z = (observed - expected) / sd if sd > 0 else np.zeros(37)
    p = 2 * (1 - stats.norm.cdf(np.abs(z)))
    return pd.DataFrame({
        "Число": list(range(37)),
        "Раз": observed,
        "Ожидание": round(expected, 2),
        "Z-score": np.round(z, 2),
        "p-value": np.round(p, 4),
        "Значимо": ["да" if pv < 0.05 else "нет" for pv in p],
    })

def pvalue_convergence(values, step=5):
    """Как p-value хи-квадрата меняется с ростом n."""
    ns = list(range(step, len(values) + 1, step))
    if len(values) not in ns:
        ns.append(len(values))
    ps = []
    for n in ns:
        _, _, p = uniformity_test(values[:n])
        ps.append(p)
    return ns, ps

def monte_carlo(n_spins=10000, seed=42):
    """Симуляция n_spins случайных спинов и бэктест стратегий."""
    rng = np.random.default_rng(seed)
    vals = rng.integers(0, 37, size=n_spins).tolist()
    return backtest(vals)

def mann_whitney(values):
    """Сравнение первой и второй половины выборки."""
    n = len(values)
    if n < 6:
        return None, None
    mid = n // 2
    a, b = values[:mid], values[mid:]
    try:
        stat, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        return stat, p
    except Exception:
        return None, None

def backtest(values, initial=1000, bet=10):
    results = {}

    bal, wins, played = initial, 0, 0
    for i in range(1, len(values)):
        prev = values[i-1]
        if prev == 0:
            continue
        bet_even = not (prev % 2 == 0)
        outcome = values[i]
        played += 1
        if outcome == 0:
            bal -= bet
        elif (outcome % 2 == 0) == bet_even:
            bal += bet; wins += 1
        else:
            bal -= bet
    results['anti_last_even_odd'] = {'final': bal, 'wins': wins, 'n': played}

    k = 10
    bal, wins, played = initial, 0, 0
    for i in range(k, len(values)):
        window = values[i-k:i]
        counts = np.bincount(window, minlength=37)
        rarest = int(np.argmin(counts))
        outcome = values[i]
        played += 1
        if outcome == rarest:
            bal += 35 * bet; wins += 1
        else:
            bal -= bet
    results['rarest_last_k'] = {'final': bal, 'wins': wins, 'n': played}

    bal, cur_bet, wins, played = initial, bet, 0, 0
    for outcome in values:
        played += 1
        if outcome == 0:
            bal -= cur_bet; cur_bet *= 2
        elif outcome % 2 == 0:
            bal += cur_bet; wins += 1; cur_bet = bet
        else:
            bal -= cur_bet; cur_bet *= 2
        if cur_bet > 5000:
            break
    results['martingale_even'] = {'final': bal, 'wins': wins, 'n': played}

    bal, wins, played = initial, 0, 0
    for i in range(1, len(values)):
        prev = values[i-1]
        if prev == 0:
            continue
        target = sector_of(prev)
        outcome = values[i]
        played += 1
        if outcome == 0:
            bal -= bet
        elif sector_of(outcome) == target:
            bal += 2 * bet; wins += 1
        else:
            bal -= bet
    results['sector_last'] = {'final': bal, 'wins': wins, 'n': played}

    bal, wins, played = initial, 0, 0
    for i in range(k, len(values)):
        window = values[i-k:i]
        sec_counts = {s: 0 for s in SECTORS}
        for v in window:
            s = sector_of(v)
            if s in sec_counts:
                sec_counts[s] += 1
        target = max(sec_counts, key=sec_counts.get)
        outcome = values[i]
        played += 1
        if outcome == 0:
            bal -= bet
        elif sector_of(outcome) == target:
            bal += 2 * bet; wins += 1
        else:
            bal -= bet
    results['sector_frequent_k'] = {'final': bal, 'wins': wins, 'n': played}

    bal, wins, played = initial, 0, 0
    for i in range(k, len(values)):
        window = values[i-k:i]
        sec_counts = {s: 0 for s in SECTORS}
        for v in window:
            s = sector_of(v)
            if s in sec_counts:
                sec_counts[s] += 1
        target = min(sec_counts, key=sec_counts.get)
        outcome = values[i]
        played += 1
        if outcome == 0:
            bal -= bet
        elif sector_of(outcome) == target:
            bal += 2 * bet; wins += 1
        else:
            bal -= bet
    results['sector_rare_k'] = {'final': bal, 'wins': wins, 'n': played}

    bal, wins, played = initial, 0, 0
    for i in range(1, len(values)):
        prev = values[i-1]
        if prev == 0:
            continue
        target = "black" if color_of(prev) == "red" else "red"
        outcome = values[i]
        played += 1
        if outcome == 0:
            bal -= bet
        elif color_of(outcome) == target:
            bal += bet; wins += 1
        else:
            bal -= bet
    results['color_anti_last'] = {'final': bal, 'wins': wins, 'n': played}

    bal, wins, played = initial, 0, 0
    for i in range(k, len(values)):
        window = values[i-k:i]
        reds = sum(1 for v in window if color_of(v) == "red")
        blacks = sum(1 for v in window if color_of(v) == "black")
        target = "red" if reds >= blacks else "black"
        outcome = values[i]
        played += 1
        if outcome == 0:
            bal -= bet
        elif color_of(outcome) == target:
            bal += bet; wins += 1
        else:
            bal -= bet
    results['color_frequent_k'] = {'final': bal, 'wins': wins, 'n': played}

    bal, wins, played = initial, 0, 0
    for outcome in values:
        played += 1
        if outcome == 0:
            bal += 35 * bet; wins += 1
        else:
            bal -= bet
    results['zero_each_spin'] = {'final': bal, 'wins': wins, 'n': played}

    bal, wins, played = initial, 0, 0
    for i in range(1, len(values)):
        prev = values[i-1]
        if prev == 0:
            continue
        target = column_of(prev)
        outcome = values[i]
        played += 1
        if outcome == 0:
            bal -= bet
        elif column_of(outcome) == target:
            bal += 2 * bet; wins += 1
        else:
            bal -= bet
    results['column_last'] = {'final': bal, 'wins': wins, 'n': played}

    return results