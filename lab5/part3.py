from itertools import combinations

import numpy as np
from scipy import stats

# Оси массива: станок (Jetta, Turk), поставщик (1–4), парашют (1–5)
X = np.array([[[20.6, 18.0, 19.0, 21.3, 13.2],
               [22.6, 24.6, 19.6, 23.8, 27.1],
               [27.7, 18.6, 20.8, 25.1, 17.7],
               [21.5, 20.0, 21.1, 23.9, 16.0]],
              [[18.5, 24.0, 17.2, 19.9, 18.0],
               [26.3, 25.3, 24.0, 21.2, 24.5],
               [20.6, 25.2, 20.8, 24.7, 22.9],
               [25.4, 19.9, 22.6, 17.5, 20.4]]], dtype=float)
alpha = 0.05
a, b, r = X.shape

# 1) Суммы квадратов по факторам, взаимодействию и ошибке
cell_means = X.mean(axis=2)
means_a = cell_means.mean(axis=1)
means_b = cell_means.mean(axis=0)
x_mean = cell_means.mean()
interaction = cell_means - means_a[:, None] - means_b + x_mean
ss_a = b * r * np.sum((means_a - x_mean)**2)
ss_b = a * r * np.sum((means_b - x_mean)**2)
ss_ab = r * np.sum(interaction**2)
ss_error = np.sum((X - cell_means[:, :, None])**2)
ss_total = np.sum((X - x_mean)**2)
ss = np.array([ss_a, ss_b, ss_ab, ss_error])
df = np.array([a - 1, b - 1, (a - 1) * (b - 1), a * b * (r - 1)])
ms = ss / df

# 2) F-критерии для двух факторов и их взаимодействия
F_obs = ms[:3] / ms[3]
F_crit = stats.f.isf(alpha, df[:3], df[3])
p = stats.f.sf(F_obs, df[:3], df[3])

print(f"Станков: {a}, поставщиков: {b}, повторений: {r}, alpha = {alpha}")
print(f"Средние по станкам: Jetta = {means_a[0]:.3f}, Turk = {means_a[1]:.3f}")
print("Средние по поставщикам:", ", ".join(f"{value:.2f}" for value in means_b))
print(f"{'Источник':<16} {'SS':>10} {'df':>3} {'MS':>10}"
      f" {'F набл':>9} {'p':>8} {'F кр':>9}")
names = ("Станок", "Поставщик", "Взаимодействие")
for i, name in enumerate(names):
    print(f"{name:<16} {ss[i]:10.5f} {df[i]:3d} {ms[i]:10.5f}"
          f" {F_obs[i]:9.4f} {p[i]:8.6f} {F_crit[i]:9.4f}")
print(f"{'Ошибка':<16} {ss_error:10.5f} {df[3]:3d} {ms[3]:10.5f}")
print(f"{'Итого':<16} {ss_total:10.5f} {X.size - 1:3d}")
significant = [name for name, F, crit in zip(names, F_obs, F_crit) if F > crit]
print("Значимые эффекты:", ", ".join(significant) or "нет")

# 3) Сравнение средних поставщиков с поправкой Бонферрони
pairs = list(combinations(range(b), 2))
se_diff = np.sqrt(2 * ms[3] / (a * r))
diffs = np.array([means_b[i] - means_b[j] for i, j in pairs])
t_obs = np.abs(diffs) / se_diff
p_adj = np.minimum(1, len(pairs) * 2 * stats.t.sf(t_obs, df[3]))

print("\nПоставщики (поправка Бонферрони)")
for (i, j), diff, p_pair in zip(pairs, diffs, p_adj):
    result = "значимо" if p_pair < alpha else "не значимо"
    print(f"{i + 1} - {j + 1}: разность = {diff:5.2f}, p = {p_pair:.6f}, {result}")
