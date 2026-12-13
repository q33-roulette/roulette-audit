import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import shutil
from datetime import datetime
from analysis import (uniformity_test, runs_test, autocorrelation, backtest,
                      color_of, sector_of, column_of, SECTORS, COLUMNS,
                      STRATEGY_NAMES_RU, EXPECTED_WINRATE, per_number_stats,
                      pvalue_convergence, monte_carlo, mann_whitney)

st.set_page_config(page_title="Аудит ГСЧ рулетки", layout="wide")

# ---------- CSS ----------
st.markdown("""
<style>
h1 { text-align: center !important; margin-bottom: 0.2rem !important; }
.stCaption { text-align: center !important; margin-bottom: 1rem !important; }

div[data-testid="stMetricValue"] { font-size: 18px !important; }
div[data-testid="stMetricLabel"] { font-size: 12px !important; }
div[data-testid="stMetricDelta"] { font-size: 11px !important; }
div[data-testid="stMetric"] { padding: 4px 8px !important; }

div[data-testid="stDataFrame"] { font-size: 12px !important; }

.block-container { padding-top: 1rem; padding-bottom: 1rem; }
hr { margin: 0.8rem 0 !important; }
h3 { margin-top: 0.5rem !important; margin-bottom: 0.3rem !important; }

div[data-testid="stImage"] { text-align: center !important; margin: 0 !important; }
div[data-testid="stImage"] img { max-width: 100% !important; }
</style>
""", unsafe_allow_html=True)

st.title("🎰 Аудит ГСЧ рулетки (0–36)")
st.caption("Исследовательский инструмент: равномерность, случайность, бэктест стратегий")

DATA_FILE = "data.csv"
BACKUP_FILE = "data_backup.csv"
LOG_FILE = "actions.log"

def log_action(msg):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat()} | {msg}\n")

def backup_data():
    if os.path.exists(DATA_FILE):
        shutil.copy(DATA_FILE, BACKUP_FILE)

# ---------- Боковая панель ----------
st.sidebar.header("Добавить число")
new_val = st.sidebar.number_input("Число (0–36)", min_value=0, max_value=36, step=1, value=0)
if st.sidebar.button("Добавить"):
    with open(DATA_FILE, "a") as f:
        f.write(f"{pd.Timestamp.now().isoformat()},{new_val}\n")
    backup_data()
    log_action(f"добавлено {new_val}")
    st.sidebar.success(f"Добавлено: {new_val}")

if st.sidebar.button("↩️ Удалить последнее"):
    try:
        if os.path.exists(DATA_FILE):
            with open(DATA_FILE, "r") as f:
                lines = f.readlines()
            if lines:
                with open(DATA_FILE, "w") as f:
                    f.writelines(lines[:-1])
                log_action("удалено последнее")
                st.sidebar.success("Последнее число удалено")
            else:
                st.sidebar.warning("Файл пуст")
        else:
            st.sidebar.warning("Нет данных")
    except Exception as e:
        st.sidebar.error(f"Ошибка: {e}")

st.sidebar.markdown("---")
st.sidebar.subheader("Массовый ввод (до 36 чисел)")
bulk = st.sidebar.text_area("Числа через запятую или пробел", "17, 0, 32, 15, 8")
if st.sidebar.button("Добавить все"):
    try:
        nums = [int(x) for x in bulk.replace(",", " ").split() if x.strip()]
        if len(nums) > 36:
            st.sidebar.error(f"Слишком много чисел: {len(nums)}. Максимум 36.")
        elif not all(0 <= n <= 36 for n in nums):
            st.sidebar.error("Все числа должны быть в диапазоне 0–36")
        else:
            with open(DATA_FILE, "a") as f:
                for n in nums:
                    f.write(f"{pd.Timestamp.now().isoformat()},{n}\n")
            backup_data()
            log_action(f"массовый ввод {nums}")
            st.sidebar.success(f"Добавлено {len(nums)} чисел")
    except Exception as e:
        st.sidebar.error(f"Ошибка: {e}")

st.sidebar.markdown("---")
st.sidebar.subheader("📥 Загрузить CSV")
uploaded = st.sidebar.file_uploader("Файл с колонками «время, число»", type=["csv"])
if uploaded is not None:
    try:
        up_df = pd.read_csv(uploaded, names=["timestamp", "value"])
        up_df["value"] = up_df["value"].astype(int)
        assert up_df["value"].between(0, 36).all(), "Значения должны быть в диапазоне 0–36"
        if len(up_df) > 36:
            st.sidebar.error(f"В файле {len(up_df)} строк. Максимум 36.")
        else:
            with open(DATA_FILE, "a") as f:
                for _, row in up_df.iterrows():
                    f.write(f"{row['timestamp']},{int(row['value'])}\n")
            backup_data()
            log_action(f"загружено {len(up_df)} строк")
            st.sidebar.success(f"Загружено {len(up_df)} строк")
    except Exception as e:
        st.sidebar.error(f"Ошибка загрузки: {e}")

try:
    df = pd.read_csv(DATA_FILE, names=["timestamp", "value"])
    df["value"] = df["value"].astype(int)
except (FileNotFoundError, pd.errors.EmptyDataError):
    df = pd.DataFrame(columns=["timestamp", "value"])

if len(df) > 0:
    st.sidebar.markdown("---")
    st.sidebar.subheader("📤 Скачать CSV")
    csv_bytes = df.to_csv(index=False, header=False).encode("utf-8")
    st.sidebar.download_button(
        "Скачать data.csv",
        data=csv_bytes,
        file_name="data.csv",
        mime="text/csv",
    )

if len(df) == 0:
    st.info("Нет данных. Добавьте числа через панель слева или загрузите CSV.")
    st.stop()

values = df["value"].tolist()

# ---------- Метрики ----------
observed, chi2, p_uni = uniformity_test(values)
z, p_runs = runs_test(values)
ac = autocorrelation(values)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Всего значений", len(values))
m2.metric("Хи-квадрат p", f"{p_uni:.3f}",
          "равномерно" if p_uni > 0.05 else "смещение?")
m3.metric("Тест серий p",
          f"{p_runs:.3f}" if p_runs is not None else "—",
          "случайно" if p_runs is not None and p_runs > 0.05 else "зависимость?")
m4.metric("Автокорреляция", f"{ac[0]:.2f}" if not np.isnan(ac[0]) else "—")

st.markdown("---")

# ---------- Графики ----------
n = len(values)
p0 = 1 / 37
expected_count = n * p0
sd = np.sqrt(n * p0 * (1 - p0))
ci_low = expected_count - 1.96 * sd
ci_high = expected_count + 1.96 * sd

color_counts = {"red": 0, "black": 0, "green": 0}
sec_counts = {s: 0 for s in SECTORS}; sec_counts["zero"] = 0
col_counts = {c: 0 for c in COLUMNS}; col_counts["zero"] = 0
for v in values:
    color_counts[color_of(v)] += 1
    sec_counts[sector_of(v)] += 1
    col_counts[column_of(v)] += 1

outer_l, outer_c, outer_r = st.columns([1, 2, 1])

with outer_c:
    g1, g2 = st.columns(2, gap="small")
    with g1:
        st.markdown("**Частота чисел 0–36**")
        fig1, ax1 = plt.subplots(figsize=(3.2, 1.6), dpi=100)
        ax1.bar(range(37), observed, color="steelblue")
        ax1.axhline(expected_count, color="r", ls="--", linewidth=0.5)
        ax1.axhline(ci_low, color="orange", ls=":", linewidth=0.5)
        ax1.axhline(ci_high, color="orange", ls=":", linewidth=0.5)
        ax1.set_xlabel("число", fontsize=5)
        ax1.set_ylabel("раз", fontsize=5)
        ax1.tick_params(labelsize=4)
        plt.tight_layout(pad=0.2)
        st.pyplot(fig1, use_container_width=False)

    with g2:
        st.markdown("**Последовательность**")
        fig2, ax2 = plt.subplots(figsize=(3.2, 1.6), dpi=100)
        ax2.plot(range(1, len(values)+1), values, marker="o", ms=1, linewidth=0.5, color="darkorange")
        ax2.set_xlabel("номер спина", fontsize=5)
        ax2.set_ylabel("число", fontsize=5)
        ax2.tick_params(labelsize=4)
        plt.tight_layout(pad=0.2)
        st.pyplot(fig2, use_container_width=False)

    g3, g4 = st.columns(2, gap="small")
    with g3:
        st.markdown("**Цвета**")
        fig3, ax3 = plt.subplots(figsize=(3.2, 1.6), dpi=100)
        ax3.bar(["красное", "чёрное", "зеро"],
                [color_counts["red"], color_counts["black"], color_counts["green"]],
                color=["#d62728", "#222222", "#2ca02c"])
        ax3.set_ylabel("раз", fontsize=5)
        ax3.tick_params(labelsize=4)
        plt.tight_layout(pad=0.2)
        st.pyplot(fig3, use_container_width=False)

    with g4:
        st.markdown("**Сходимость p-value**")
        ns, ps = pvalue_convergence(values, step=5)
        fig4, ax4 = plt.subplots(figsize=(3.2, 1.6), dpi=100)
        ax4.plot(ns, ps, marker="o", color="purple", markersize=1, linewidth=0.5)
        ax4.axhline(0.05, color="r", ls="--", linewidth=0.5)
        ax4.set_xlabel("n", fontsize=5)
        ax4.set_ylabel("p", fontsize=5)
        ax4.tick_params(labelsize=4)
        plt.tight_layout(pad=0.2)
        st.pyplot(fig4, use_container_width=False)

st.markdown("---")

# ---------- Последние 10 чисел ----------
st.subheader("Последние 10 чисел")
last10 = values[-10:][::-1]
cols = st.columns(10)
for i, v in enumerate(last10):
    c = color_of(v)
    bg = {"red": "#d62728", "black": "#222222", "green": "#2ca02c"}[c]
    cols[i].markdown(
        f"<div style='background:{bg};color:white;font-size:20px;"
        f"text-align:center;border-radius:50%;width:40px;height:40px;"
        f"line-height:40px;margin:auto;'>{v}</div>",
        unsafe_allow_html=True,
    )

st.markdown("---")

# ---------- Таблицы ----------
t1, t2 = st.columns(2, gap="medium")

with t1:
    st.markdown("**Распределение по секторам**")
    sec_df = pd.DataFrame([
        {"Сектор": k, "Раз": v, "Доля": round(v/len(values), 3),
         "Ожидание": round(12/37 if k != "zero" else 1/37, 3)}
        for k, v in sec_counts.items()
    ])
    sec_df["Отклонение"] = round(sec_df["Доля"] - sec_df["Ожидание"], 3)
    st.dataframe(sec_df, use_container_width=True, height=180)

    st.markdown("**Распределение по колонкам**")
    col_df = pd.DataFrame([
        {"Колонка": k, "Раз": v, "Доля": round(v/len(values), 3),
         "Ожидание": round(12/37 if k != "zero" else 1/37, 3)}
        for k, v in col_counts.items()
    ])
    st.dataframe(col_df, use_container_width=True, height=180)

with t2:
    st.markdown("**Z-оценка и p-value по числам**")
    num_df = per_number_stats(values)
    num_df = num_df.rename(columns={
        "Z-score": "Z-оценка", "p-value": "p-value", "Значимо": "Значимо"
    })
    st.dataframe(num_df, use_container_width=True, height=390)

st.markdown("---")

# ---------- Бэктест (с цветной подсветкой) ----------
st.subheader("Бэктест стратегий")
res = backtest(values)
bt = pd.DataFrame([
    {"Стратегия": STRATEGY_NAMES_RU.get(k, k),
     "Банк %": round(v["final"] / 1000 * 100, 1),
     "Выигрышей": v["wins"],
     "Ставок": v["n"],
     "Винрейт %": round(100 * v["wins"] / v["n"], 1) if v["n"] else 0,
     "Ожидание %": EXPECTED_WINRATE.get(k, "—"),
     "ROI %": round((v["final"] - 1000) / 1000 * 100, 1)}
    for k, v in res.items()
])

def color_bank(val):
    """Зелёный — прибыль, жёлтый — около нуля, красный — убыток."""
    try:
        v = float(val)
    except (TypeError, ValueError):
        return ""
    if v > 100:
        return "background-color: #28a745; color: #ffffff; font-weight: bold;"
    if v >= 90:
        return "background-color: #ffc107; color: #212529; font-weight: bold;"
    return "background-color: #dc3545; color: #ffffff; font-weight: bold;"

st.dataframe(
    bt.style.map(color_bank, subset=["Банк %"]),
    use_container_width=True, height=360
)

st.caption(
    "«Банк %» — остаток от стартового банка (1000): "
    "🟩 >100% (прибыль), 🟨 90–100% (около нуля), 🟥 <90% (убыток). "
    "Ожидаемые винрейты: 48.6% (чёт/цвет), 32.4% (сектор/колонка), 2.7% (число)."
)

st.markdown("---")

# ---------- Монте-Карло и Манн–Уитни ----------
mc_col, mw_col = st.columns(2, gap="medium")

with mc_col:
    st.markdown("**Симуляция Монте-Карло**")
    if st.button("Симулировать 10 000 спинов"):
        with st.spinner("Симуляция..."):
            mc = monte_carlo(10000)
        mc_df = pd.DataFrame([
            {"Стратегия": STRATEGY_NAMES_RU.get(k, k),
             "Банк %": round(v["final"] / 1000 * 100, 1),
             "Винрейт %": round(100 * v["wins"] / v["n"], 1) if v["n"] else 0}
            for k, v in mc.items()
        ])
        st.dataframe(
            mc_df.style.map(color_bank, subset=["Банк %"]),
            use_container_width=True, height=320
        )
        st.caption("На длинной дистанции все стратегии проигрывают.")

with mw_col:
    st.markdown("**Сравнение половин (тест Манна–Уитни)**")
    if len(values) >= 6:
        stat, p = mann_whitney(values)
        if stat is not None:
            st.write(f"U = {stat:.1f}, p = {p:.4f}")
            if p < 0.05:
                st.warning("Различие статистически значимо (p < 0.05)")
            else:
                st.info("Различие не значимо — половины неотличимы")
    else:
        st.info("Нужно минимум 6 значений для сравнения.")

st.markdown("---")

# ---------- Вывод ----------
st.subheader("Интерпретация")
n = len(values)
ci = 1.96 * np.sqrt(0.5 * 0.5 / n) * 100
p_runs_str = f"{p_runs:.4f}" if p_runs is not None else "—"
st.markdown(f"""
- **n = {n}**, ширина 95% доверительного интервала для доли ≈ **±{ci:.1f}%**
- p-value равномерности = **{p_uni:.4f}**
- p-value теста серий = **{p_runs_str}**
- **Вывод:** на выборке {n} предсказание следующего числа статистически невозможно;
  методику воспроизвести может любой, прогноз — нет.
""")

st.sidebar.markdown("---")
confirm = st.sidebar.checkbox("Подтвердить очистку")
if st.sidebar.button("🗑 Очистить данные", disabled=not confirm):
    open(DATA_FILE, "w").close()
    log_action("очистка всех данных")
    st.sidebar.warning("Данные очищены. Обновите страницу.")