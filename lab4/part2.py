import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from pathlib import Path

Y = np.array([11484, 9348, 8429, 10079, 9240, 8862, 6216, 8253,
              8038, 7476, 5911, 7950, 6134, 5868, 3160, 5872], dtype=float)
X1 = np.array([2.26, 2.54, 3.07, 2.91, 2.73, 2.77, 3.59, 3.23,
               2.60, 2.89, 3.77, 3.64, 2.82, 2.96, 4.24, 3.69])
X2 = np.array([3.49, 2.85, 4.06, 3.64, 3.21, 3.66, 3.76, 3.49,
               3.13, 3.20, 3.65, 3.60, 2.94, 3.12, 3.58, 3.53])
n, m = len(Y), 2
alpha = 0.05
nu = n - m - 1

# Оценки коэффициентов методом наименьших квадратов
X = np.column_stack([np.ones(n), X1, X2])
b = np.linalg.lstsq(X, Y, rcond=None)[0]
y_calc = X @ b
e = Y - y_calc
Q_res = np.sum(e**2)
s2 = Q_res / nu
R2 = 1 - Q_res / np.sum((Y - Y.mean())**2)
R2_adj = 1 - (1 - R2) * (n - 1) / nu

# 1) Значимость уравнения: H0: beta1 = beta2 = 0
F_obs = (R2 / m) / ((1 - R2) / nu)
F_crit = stats.f.ppf(1 - alpha, m, nu)

# 2) Значимость коэффициентов: H0: betaj = 0
cov_b = s2 * np.linalg.inv(X.T @ X)
se = np.sqrt(np.diag(cov_b))
t_obs = b / se
t_crit = stats.t.ppf(1 - alpha / 2, nu)

print(f"n = {n}, m = {m}, v = {nu}")
print(f"y = {b[0]:.4f} + ({b[1]:.4f})x1 + ({b[2]:.4f})x2")
print(f"Остаточная сумма квадратов = {Q_res:.4f}")
print(f"Остаточная дисперсия s^2 = {s2:.4f}")
print(f"R^2 = {R2:.4f}, скорректированный R^2 = {R2_adj:.4f}")
print(f"F набл = {F_obs:.4f}, F кр = {F_crit:.4f}")
print(f"Уравнение {'значимо' if F_obs > F_crit else 'не значимо'}")
print(f"t кр = {t_crit:.4f}")
for j in range(m + 1):
    result = 'значим' if abs(t_obs[j]) > t_crit else 'не значим'
    print(f"b{j} = {b[j]:.4f}, SE = {se[j]:.4f}, t = {t_obs[j]:.4f}: {result}")

# 3) Знаки коэффициентов интерпретируются при неизменном другом факторе
print("Рост цены роз связан со снижением спроса на розы.")
print("Рост цены гвоздик связан с увеличением спроса на розы.")

# 4) График фактического и расчётного спроса
out_dir = Path(__file__).resolve().parent / "report_assets"
out_dir.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12})
quarters = np.arange(1, n + 1)
fig, ax = plt.subplots(figsize=(8, 4.7))
ax.plot(quarters, Y, "o-", color="black", label="Фактический спрос")
ax.plot(quarters, y_calc, "s--", color="gray", label="Модель МНК")
ax.set_xlabel("Квартал")
ax.set_ylabel("Спрос на розы Y")
ax.set_title("Фактический и расчётный спрос")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(out_dir / "plot_part2.png", dpi=200, bbox_inches="tight")

if __name__ == "__main__":
    plt.show()
