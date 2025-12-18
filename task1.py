# -*- coding: utf-8 -*-
"""
Модели линейной и полиномиальной регрессии с оценкой качества
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score

# ==================== Часть 1: Полиномиальная регрессия ====================

print("=" * 80)
print("ЧАСТЬ 1: ПОЛИНОМИАЛЬНАЯ РЕГРЕССИЯ")
print("=" * 80)

# Импортируем данные
X = np.array([258.0, 270.0, 294.0, 320.0, 342.0, 368.0, 396.0, 446.0, 480.0, 586.0])[:, np.newaxis]
y = np.array([236.4, 234.4, 252.8, 298.6, 314.2, 342.2, 360.8, 368.0, 391.2, 390.8])

# Создаем точки для предсказания
X_ = np.arange(250, 600, 10)[:, np.newaxis]

# 1. Линейная регрессия
lr = LinearRegression()
lr.fit(X, y)
y_lr = lr.predict(X_)

# Оценка линейной модели
y_pred_lr = lr.predict(X)
mse_lr = mean_squared_error(y, y_pred_lr)
r2_lr = r2_score(y, y_pred_lr)

print(f"\nЛинейная регрессия:")
print(f"  MSE на обучающей выборке: {mse_lr:.2f}")
print(f"  R² на обучающей выборке: {r2_lr:.4f}")
print(f"  Коэффициенты: a = {lr.coef_[0]:.4f}, b = {lr.intercept_:.4f}")

# 2. Полиномиальная регрессия (степень 2)
pr = LinearRegression()
quadratic = PolynomialFeatures(degree=2)
X_quad = quadratic.fit_transform(X)
pr.fit(X_quad, y)

# Предсказания для полиномиальной модели
X_quad_ = quadratic.fit_transform(X_)
y_pr = pr.predict(X_quad_)

# Оценка полиномиальной модели
y_pred_pr = pr.predict(X_quad)
mse_pr = mean_squared_error(y, y_pred_pr)
r2_pr = r2_score(y, y_pred_pr)

print(f"\nПолиномиальная регрессия (степень 2):")
print(f"  MSE на обучающей выборке: {mse_pr:.2f}")
print(f"  R² на обучающей выборке: {r2_pr:.4f}")

# Задание 1: Сравнение моделей
print("\n" + "=" * 50)
print("ЗАДАНИЕ 1: Сравнение качества моделей")
print("=" * 50)

print(f"\nСравнение метрик на обучающей выборке:")
print(f"{'Метрика':<30} {'Линейная':<15} {'Полином (степень 2)':<15}")
print(f"{'-' * 60}")
print(f"{'MSE':<30} {mse_lr:<15.2f} {mse_pr:<15.2f}")
print(f"{'R²':<30} {r2_lr:<15.4f} {r2_pr:<15.4f}")

# Визуализация
plt.figure(figsize=(10, 6))
plt.scatter(X, y, label='Тренировочные точки', s=50, color='blue')
plt.plot(X_, y_lr, label=f'Линейная (R²={r2_lr:.3f})', linewidth=2, color='red')
plt.plot(X_, y_pr, label=f'Полиномиальная 2-й степени (R²={r2_pr:.3f})', linewidth=2, color='green')
plt.title('Сравнение линейной и полиномиальной регрессий', fontsize=14)
plt.xlabel('X', fontsize=12)
plt.ylabel('y', fontsize=12)
plt.legend(loc='upper left')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ==================== Часть 2: Новые данные ====================

print("\n" + "=" * 80)
print("ЧАСТЬ 2: НОВЫЙ НАБОР ДАННЫХ")
print("=" * 80)

# Новые данные
x_new = np.array([10, 12, 15, 20, 25, 30, 34, 40, 47, 54, 57])[:, np.newaxis]
y_new = np.array([80, 75, 70, 63, 65, 70, 76, 85, 90, 92, 87])

# Создаем точки для предсказания
x_new_ = np.linspace(8, 60, 100)[:, np.newaxis]

# Задание 2: Построение полиномиальной модели для новых данных
degrees = [1, 2, 3, 5, 10, 15]
models = {}
predictions = {}

plt.figure(figsize=(15, 10))
for i, degree in enumerate(degrees, 1):
    plt.subplot(2, 3, i)

    # Создаем полиномиальные признаки
    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(x_new)

    # Обучаем модель
    model = LinearRegression()
    model.fit(X_poly, y_new)

    # Сохраняем модель и предсказания
    models[degree] = model
    X_poly_ = poly.fit_transform(x_new_)
    y_pred_ = model.predict(X_poly_)
    predictions[degree] = y_pred_

    # Вычисляем метрики
    y_pred_train = model.predict(X_poly)
    mse = mean_squared_error(y_new, y_pred_train)
    r2 = r2_score(y_new, y_pred_train)

    # Визуализация
    plt.scatter(x_new, y_new, label='Данные', color='blue', s=50)
    plt.plot(x_new_, y_pred_, label=f'Степень {degree}', color='red', linewidth=2)
    plt.title(f'Степень полинома: {degree}\nMSE: {mse:.2f}, R²: {r2:.4f}')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.legend()
    plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Задание 3: Сравнение моделей с разными степенями полинома
print("\n" + "=" * 50)
print("ЗАДАНИЕ 3: Сравнение полиномов разных степеней")
print("=" * 50)

print(f"\n{'Степень':<10} {'MSE':<15} {'R²':<15} {'Вывод':<30}")
print(f"{'-' * 70}")

best_r2 = -np.inf
best_degree = 0
best_model = None

for degree in degrees:
    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(x_new)
    model = LinearRegression()
    model.fit(X_poly, y_new)

    y_pred = model.predict(X_poly)
    mse = mean_squared_error(y_new, y_pred)
    r2 = r2_score(y_new, y_pred)

    # Анализ качества
    if r2 > best_r2:
        best_r2 = r2
        best_degree = degree
        best_model = model

    # Определяем вывод о качестве
    if degree == 1:
        conclusion = "Линейная модель"
    elif degree <= 3:
        conclusion = "Хорошее соответствие"
    elif degree <= 5:
        conclusion = "Возможное переобучение"
    else:
        conclusion = "Высокий риск переобучения"

    print(f"{degree:<10} {mse:<15.4f} {r2:<15.4f} {conclusion:<30}")

print(f"\nЛучшая модель: степень {best_degree} с R² = {best_r2:.4f}")

# ==================== Часть 3: Разделение на обучающую и тестовую выборки ====================

print("\n" + "=" * 80)
print("ЧАСТЬ 3: РАЗДЕЛЕНИЕ НА ОБУЧАЮЩУЮ И ТЕСТОВУЮ ВЫБОРКИ")
print("=" * 80)

# Используем исходные данные для демонстрации
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print(f"\nРазмер обучающей выборки: {X_train.shape[0]} объектов")
print(f"Размер тестовой выборки: {X_test.shape[0]} объектов")

# Обучаем линейную модель на обучающей выборке
lr_split = LinearRegression()
lr_split.fit(X_train, y_train)

# Оценка на обучающей и тестовой выборках
y_train_pred = lr_split.predict(X_train)
y_test_pred = lr_split.predict(X_test)

train_mse = mean_squared_error(y_train, y_train_pred)
test_mse = mean_squared_error(y_test, y_test_pred)
train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)

print(f"\nЛинейная регрессия с разделением:")
print(f"{'Метрика':<20} {'Обучающая':<15} {'Тестовая':<15}")
print(f"{'-' * 50}")
print(f"{'MSE':<20} {train_mse:<15.2f} {test_mse:<15.2f}")
print(f"{'R²':<20} {train_r2:<15.4f} {test_r2:<15.4f}")

# ==================== Часть 4: Перекрестная проверка ====================

print("\n" + "=" * 80)
print("ЧАСТЬ 4: ПЕРЕКРЕСТНАЯ ПРОВЕРКА")
print("=" * 80)

# Перекрестная проверка для линейной модели
cv_scores = cross_val_score(LinearRegression(), X, y, cv=4, scoring='r2')

print(f"\nРезультаты перекрестной проверки (R²):")
for i, score in enumerate(cv_scores, 1):
    print(f"  Склад {i}: {score:.4f}")

print(f"\nСредний R²: {cv_scores.mean():.4f}")
print(f"Стандартное отклонение: {cv_scores.std():.4f}")

# ==================== Заключение ====================

print("\n" + "=" * 80)
print("ВЫВОДЫ")
print("=" * 80)

print("""
1. Для исходных данных полиномиальная регрессия 2-й степени показывает 
   лучшее качество, чем линейная модель (более высокий R²).

2. При работе с новыми данными:
   - Полиномы низких степеней (2-3) обычно дают хороший баланс между
     точностью и обобщающей способностью.
   - Полиномы высоких степеней (10-15) могут идеально соответствовать
     обучающим данным, но имеют высокий риск переобучения.

3. Разделение на обучающую и тестовую выборки позволяет оценить 
   реальную обобщающую способность модели.

4. Перекрестная проверка дает более надежную оценку качества модели,
   чем оценка на одной тестовой выборке.

Рекомендации:
- Начинайте с простых моделей (линейная, полином 2-й степени)
- Используйте разделение данных и перекрестную проверку
- Избегайте полиномов слишком высоких степеней для предотвращения переобучения
""")