import numpy as np
from scipy import stats

# Оси массива: автоколебание, нагревание, номер замера
X = np.array([[[12, 24], [26, 16]],
              [[18, 28], [101, 113]]], dtype=float)
alpha = 0.05
a, b, r = X.shape

# 1) Анализ без повторений по средним двух замеров
cell_means = X.mean(axis=2)
means_a = cell_means.mean(axis=1)
means_b = cell_means.mean(axis=0)
x_mean = cell_means.mean()
ss_a = b * np.sum((means_a - x_mean)**2)
ss_b = a * np.sum((means_b - x_mean)**2)
ss_total = np.sum((cell_means - x_mean)**2)
ss_error = ss_total - ss_a - ss_b
ss = np.array([ss_a, ss_b, ss_error])
df = np.array([a - 1, b - 1, (a - 1) * (b - 1)])

# 2) Анализ с повторениями по восьми исходным замерам
ss_within = np.sum((X - cell_means[:, :, None])**2)
ss_rep = np.append(r * ss, ss_within)
df_rep = np.append(df, a * b * (r - 1))


def print_anova(names, ss_values, df_values):
    ms = ss_values / df_values
    F_obs = ms[:-1] / ms[-1]
    F_crit = stats.f.isf(alpha, df_values[:-1], df_values[-1])
    p = stats.f.sf(F_obs, df_values[:-1], df_values[-1])
    print(f"{'Источник':<16} {'SS':>10} {'df':>3} {'MS':>10}"
          f" {'F набл':>9} {'p':>8} {'F кр':>9}")
    for i, name in enumerate(names):
        print(f"{name:<16} {ss_values[i]:10.4f} {df_values[i]:3d} {ms[i]:10.4f}"
              f" {F_obs[i]:9.4f} {p[i]:8.6f} {F_crit[i]:9.4f}")
    print(f"{'Ошибка':<16} {ss_values[-1]:10.4f} {df_values[-1]:3d} {ms[-1]:10.4f}")
    print(f"{'Итого':<16} {ss_values.sum():10.4f} {df_values.sum():3d}")
    significant = [name for name, F, crit in zip(names, F_obs, F_crit) if F > crit]
    print("Значимые эффекты:", ", ".join(significant) or "нет")
    return F_obs, F_crit, p


print("Средние в ячейках:")
for row in cell_means:
    print("  ".join(f"{value:.2f}" for value in row))
print("\nБез повторений (по средним)")
F_obs, F_crit, p = print_anova(("Автоколебание", "Нагревание"), ss, df)

print("\nС повторениями (все восемь замеров)")
F_obs_rep, F_crit_rep, p_rep = print_anova(
    ("Автоколебание", "Нагревание", "Взаимодействие"), ss_rep, df_rep
)
heating_effect = cell_means[:, 1] - cell_means[:, 0]
print(f"Прирост от нагревания: {heating_effect[0]:.1f} и {heating_effect[1]:.1f}")
