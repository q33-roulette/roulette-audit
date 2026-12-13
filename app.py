import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from analysis import (uniformity_test, runs_test, autocorrelation, backtest,
                      color_of, sector_of, SECTORS, STRATEGY_NAMES_RU,
                      EXPECTED_WINRATE)

st.set_page_config(page_title="Roulette RNG Audit", layout="wide")
st.title("🎰 Аудит RNG рулетки (0–36)")
st.caption("Исследовательский инструмент: равномерность, случайность, бэктест стратегий")

DATA_FILE = "data.csv"

# ---------- Ввод ----------
st.sidebar.header("Добавить число")
new_val = st.sidebar.number_input("Число (0–36)", min_value=0, max_value=36, step=1, value=0)
if st.sidebar.button("Добавить"):
    with open(DATA_FILE, "a") as f:
        f.write(f"{pd.Timestamp.now().isoformat()},{new_val}\n")
    st.sidebar.success(f"Добавлено: {new_val}")

st.sidebar.markdown("---")
st.sidebar.subheader("Массовый ввод (до 36 чисел)")
bulk = st.sidebar.text_area("Числа через запятую/пробел", "17, 0, 32, 15, 8")
if st.sidebar.button("Добавить все"):
    try:
        nums = [int(x) for x in bulk.replace(",", " ").split() if x.strip()]
        if len(nums) > 36:
            st.sidebar.error(f"Слишком много чисел: {len(nums)}. Максимум 36.")
        elif not all(0 <= n <= 36 for n in nums):
            st.sidebar.error("Все числа должны быть 0–36")
        else:
            with open(DATA_FILE, "a") as f:
                for n in nums:
                    f.write(f"{pd.Timestamp.now().isoformat()},{n}\n")
            st.sidebar.success(f"Добавлено {len(nums)} чисел")
    except Exception as e:
        st.sidebar.error(f"Ошибка: {e}")

# ---------- Импорт / экспорт CSV ----------
st.sidebar.markdown("---")
st.sidebar.subheader("📥 Загрузить CSV")
uploaded = st.sidebar.file_uploader("Файл с колонками timestamp,value", type=["csv"])
if uploaded is not None:
    try:
        up_df = pd.read_csv(uploaded, names=["timestamp", "value"])
        up_df["value"] = up_df["value"].astype(int)
        assert up_df["value"].between(0, 36).all(), "Значения должны быть 0–36"
        if len(up_df) > 36:
            st.sidebar.error(f"В файле {len(up_df)} строк. Максимум 36.")
        else:
            with open(DATA_FILE, "a") as f:
                for _, row in up_df.iterrows():
                    f.write(f"{row['timestamp']},{int(row['value'])}\n")
            st.sidebar.success(f"Загружено {len(up_df)} строк")
    except Exception as e:
        st.sidebar.error(f"Ошибка загрузки: {e}")

# ---------- Загрузка текущих данных ----------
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
st.write(f"**Всего значений: {len(values)}**")
st.dataframe(df.tail(20), use_container_width=True)

# ---------- Метрики ----------
col1, col2, col3 = st.columns(3)
observed, chi2, p_uni = uniformity_test(values)
z, p_runs = runs_test(values)
ac = autocorrelation(values)

col1.metric("Хи-квадрат p-value", f"{p_uni:.4f}",
            "равномерно" if p_uni > 0.05 else "смещение?")
col2.metric("Runs test p-value",
            f"{p_runs:.4f}" if p_runs is not None else "—",
            "случайно" if p_runs is not None and p_runs > 0.05 else "зависимость?")
col3.metric("Автокорр. лаг-1", f"{ac[0]:.2f}" if not np.isnan(ac[0]) else "—")

# ---------- Графики ----------
fig, axes = plt.subplots(1, 3, figsize=(18, 4))
axes[0].bar(range(37), observed, color="steelblue")
axes[0].axhline(len(values)/37, color="r", ls="--", label="ожидание")
axes[0].set_title("Частота чисел 0–36"); axes[0].legend()

axes[1].plot(range(1, len(values)+1), values, marker="o", ms=3, color="darkorange")
axes[1].set_title("Последовательность")

color_counts = {"red": 0, "black": 0, "green": 0}
sec_counts = {s: 0 for s in SECTORS}; sec_counts["zero"] = 0
for v in values:
    color_counts[color_of(v)] += 1
    sec_counts[sector_of(v)] += 1

axes[2].bar(list(color_counts.keys()), list(color_counts.values()),
            color=["#d62728", "#222222", "#2ca02c"])
axes[2].set_title("Цвета")
plt.tight_layout()
st.pyplot(fig)

# ---------- Секторы ----------
st.subheader("Распределение по секторам")
sec_df = pd.DataFrame([
    {"Сектор": k, "Раз": v, "Доля": v/len(values),
     "Ожидание": (12/37 if k != "zero" else 1/37)}
    for k, v in sec_counts.items()
])
sec_df["Отклонение"] = sec_df["Доля"] - sec_df["Ожидание"]
st.dataframe(sec_df, use_container_width=True)

# ---------- Бэктест ----------
st.subheader("Бэктест стратегий")
res = backtest(values)
bt = pd.DataFrame([
    {"Стратегия": STRATEGY_NAMES_RU.get(k, k),
     "Финал": v["final"],
     "Выигрышей": v["wins"],
     "Ставок": v["n"],
     "Винрейт %": round(100*v["wins"]/v["n"], 1) if v["n"] else 0,
     "Ожидание %": EXPECTED_WINRATE.get(k, "—"),
     "ROI %": round((v["final"] - 1000) / 1000 * 100, 1)}
    for k, v in res.items()
])
st.dataframe(bt, use_container_width=True)

st.markdown("""
**Ожидаемые винрейты при честном RNG:**
- чёт/нечёт, красное/чёрное: ≈ 48.6%
- сектор (1:2): ≈ 32.4%
- одно число (35:1): ≈ 2.7%
""")

# ---------- Вывод ----------
st.subheader("Интерпретация")
n = len(values)
ci = 1.96 * np.sqrt(0.5 * 0.5 / n) * 100
p_runs_str = f"{p_runs:.4f}" if p_runs is not None else "—"
st.markdown(f"""
- **n = {n}**, ширина 95% ДИ для доли ≈ **±{ci:.1f}%**
- p-value равномерности = **{p_uni:.4f}**
- Runs test p = **{p_runs_str}**
- **Вывод:** на выборке {n} предсказание следующего числа статистически невозможно;
  методику воспроизвести может любой, прогноз — нет.
""")

st.sidebar.markdown("---")
if st.sidebar.button("🗑 Очистить данные"):
    open(DATA_FILE, "w").close()
    st.sidebar.warning("Данные очищены. Обновите страницу.")