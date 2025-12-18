import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Генерируем данные
np.random.seed(42)
x = np.random.rand(100, 1) * 10  # 100 значений от 0 до 10
y = 8.3 * x + 7 * np.random.rand(100, 1)  # y = 8.3*x + шум

# Преобразуем x в 2D массив для sklearn
x = x.reshape(-1, 1)

# Создаем и обучаем модель
model = LinearRegression()
model.fit(x, y)

# Получаем коэффициенты
k = model.coef_[0][0]  # Угловой коэффициент
b = model.intercept_[0]  # Точка пересечения с осью ординат

# Делаем предсказания
y_pred = model.predict(x)

# Оцениваем точность
accuracy = r2_score(y, y_pred)

# Выводим результаты
print(f"Угловой коэффициент (k): {k:.4f}")
print(f"Точка пересечения с осью ординат (b): {b:.4f}")
print(f"Точность (R²): {accuracy:.4f}")

# Для сравнения с теоретическими значениями
print(f"\nТеоретические значения:")
print(f"Угловой коэффициент: 8.3")
print(f"Точка пересечения: 0.0 (только шум)")