import numpy as np
from scipy import stats

X = np.array([[140, 150, 148, 150],
              [144, 149, 149, 155],
              [142, 152, 146, 154],
              [145, 150, 147, 152]], dtype=float)
alpha = 0.05
n, k = X.shape

# 1) Средние по магазинам и разложение суммы квадратов
means = X.mean(axis=0)
x_mean = X.mean()
ss_between = n * np.sum((means - x_mean)**2)
ss_within = np.sum((X - means)**2)
ss_total = np.sum((X - x_mean)**2)

# 2) Проверка равенства средних по критерию Фишера
df_between, df_within = k - 1, X.size - k
ms_between = ss_between / df_between
ms_within = ss_within / df_within
F_obs = ms_between / ms_within
F_crit = stats.f.isf(alpha, df_between, df_within)
p = stats.f.sf(F_obs, df_between, df_within)

print(f"Наблюдений: {X.size}, магазинов: {k}, alpha = {alpha}")
print("Средние по магазинам:", ", ".join(f"{value:.2f}" for value in means))
print(f"SS между = {ss_between:.4f}, df = {df_between}, MS = {ms_between:.4f}")
print(f"SS внутри = {ss_within:.4f}, df = {df_within}, MS = {ms_within:.4f}")
print(f"SS общая = {ss_total:.4f}, df = {X.size - 1}")
print(f"F набл = {F_obs:.4f}, F кр = {F_crit:.4f}, p = {p:.6f}")
print(f"H0 о равенстве средних {'отвергается' if F_obs > F_crit else 'не отвергается'}.")
