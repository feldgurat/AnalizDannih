import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from pathlib import Path

X = np.array([25, 44, 20, 18, 29, 109, 159, 27], dtype=float)
Y = np.array([15, 12, 14, 10, 25, 49, 59, 19], dtype=float)
n = len(X)
alpha = 0.05

# 1) Оценки параметров и остаточная дисперсия
x_mean, y_mean = X.mean(), Y.mean()
Sxx = np.sum((X - x_mean)**2)
b1 = np.sum((X - x_mean) * (Y - y_mean)) / Sxx
b0 = y_mean - b1 * x_mean
y_calc = b0 + b1 * X
e = Y - y_calc
s2 = np.sum(e**2) / (n - 2)

# 2) Значимость коэффициента b1
se_b1 = np.sqrt(s2 / Sxx)
t_obs = b1 / se_b1
t_crit = stats.t.ppf(1 - alpha / 2, n - 2)

# 3) Интервальные оценки при доверительной вероятности 0.95
beta_min, beta_max = b1 - t_crit * se_b1, b1 + t_crit * se_b1
x0 = 4
mean_y = b0 + b1 * x0
d_mean = t_crit * np.sqrt(s2 * (1 / n + (x0 - x_mean)**2 / Sxx))
x_next = 6
pred_y = b0 + b1 * x_next
d_pred = t_crit * np.sqrt(s2 * (1 + 1 / n + (x_next - x_mean)**2 / Sxx))

print(f"n = {n}, v = {n - 2}")
print(f"b0 = {b0:.4f}, b1 = {b1:.4f}")
print(f"Уравнение: y = {b0:.4f} + {b1:.4f}x")
print(f"Остаточная дисперсия s^2 = {s2:.4f}")
print(f"Стандартная ошибка b1 = {se_b1:.4f}")
print(f"t набл = {t_obs:.4f}, t кр = {t_crit:.4f}")
print(f"Вывод: b1 {'значим' if abs(t_obs) > t_crit else 'не значим'}")
print(f"Интервал beta1: [{beta_min:.4f}; {beta_max:.4f}]")
print(f"При x0 = {x0}: среднее y = {mean_y:.4f}")
print(f"Интервал среднего: [{mean_y - d_mean:.4f}; {mean_y + d_mean:.4f}]")
print(f"При x(n+1) = {x_next}: прогноз y = {pred_y:.4f}")
print(f"Интервал прогноза: [{pred_y - d_pred:.4f}; {pred_y + d_pred:.4f}]")

# 4) График наблюдений и прямой МНК
out_dir = Path(__file__).resolve().parent / "report_assets"
out_dir.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12})
x_grid = np.linspace(0, 170, 200)
fig, ax = plt.subplots(figsize=(8, 4.7))
ax.scatter(X, Y, color="black", s=45, label="Наблюдения", zorder=3)
ax.plot(x_grid, b0 + b1 * x_grid, color="black", linewidth=1.5,
        label=f"МНК: y = {b0:.3f} + {b1:.3f}x")
ax.set_xlabel("Еженедельный доход X, долл. США")
ax.set_ylabel("Расходы на питание Y, долл. США")
ax.set_title("Задание 1. Парная линейная регрессия")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(out_dir / "plot_part1.png", dpi=200, bbox_inches="tight")

if __name__ == "__main__":
    plt.show()
