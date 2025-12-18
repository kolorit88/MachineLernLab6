import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.impute import SimpleImputer

# 1. Загружаем данные
df = pd.read_csv('house_price.csv')

# 2. Получаем информацию
print("=== Информация о данных ===")
df.info()

# 3. Оставляем только числовые признаки
numeric_dtypes = ['int64', 'float64']
numerics = [col for col in df.columns if df[col].dtype in numeric_dtypes]
df_numeric = df[numerics]

# 4. Удаляем столбец Id
if 'Id' in df_numeric.columns:
    df_numeric = df_numeric.drop('Id', axis=1)

# 5. Разделяем данные
X = df_numeric.drop('SalePrice', axis=1)
y = df_numeric['SalePrice']

# Заполняем пропуски медианой
imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X)

# 6. Разделяем на train/test
X_train, X_test, y_train, y_test = train_test_split(
    X_imputed, y, test_size=0.3, random_state=42
)

print(f"\nОбучающая выборка: {X_train.shape}")
print(f"Тестовая выборка: {X_test.shape}")

# 7. Обучаем LassoCV
print("\n=== LassoCV ===")
lasso = LassoCV(cv=5, random_state=42)
lasso.fit(X_train, y_train)

print(f"Alpha: {lasso.alpha_:.6f}")
print(f"R² тест: {lasso.score(X_test, y_test):.4f}")
print(f"R² train: {lasso.score(X_train, y_train):.4f}")

zero_coef = np.sum(lasso.coef_ == 0)
total_coef = len(lasso.coef_)
print(f"Нулевых коэффициентов: {zero_coef}/{total_coef} ({(zero_coef/total_coef)*100:.1f}%)")

# 8. Обучаем RidgeCV
print("\n=== RidgeCV ===")
ridge = RidgeCV(cv=5)
ridge.fit(X_train, y_train)

print(f"Alpha: {ridge.alpha_:.6f}")
print(f"R² тест: {ridge.score(X_test, y_test):.4f}")
print(f"R² train: {ridge.score(X_train, y_train):.4f}")

# Сравнение
print(f"\n=== Сравнение ===")
print(f"LassoCV R²: {lasso.score(X_test, y_test):.4f}")
print(f"RidgeCV R²: {ridge.score(X_test, y_test):.4f}")

# Выводы
print(f"\n=== Выводы ===")
print(f"1. LassoCV обнулил {zero_coef} коэффициентов из {total_coef}")
print("2. Нулевые коэффициенты = исключенные признаки")
print("3. L1-регуляризация отбирает признаки, L2-регуляризация сжимает")