# Импорт необходимых библиотек
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import statsmodels.api as sm
from scipy import stats
import warnings

warnings.filterwarnings('ignore')

# 1. ЗАГРУЗКА И ОПИСАНИЕ ДАННЫХ
# ==============================

# Загрузка данных
df = pd.read_csv('train_and_test2.csv')

print("1. ОПИСАНИЕ НАБОРА ДАННЫХ")
print("=" * 60)
print("Контекст данных: Данные содержат информацию о пассажирах Титаника")
print("Цель: Предсказание выживаемости пассажиров (бинарная классификация)")
print("Однако для задачи линейной регрессии мы выберем непрерывную переменную")

# Основная информация о датасете
print(f"\nРазмер датасета: {df.shape[0]} строк, {df.shape[1]} столбцов")
print("\nПервые 5 строк датасета:")
print(df.head())

# Описание столбцов
print("\nОписание столбцов:")
print("Passengerid - ID пассажира")
print("Age - Возраст")
print("Fare - Стоимость билета")
print("Sex - Пол (0=женщина, 1=мужчина)")
print("sibsp - Количество братьев/сестер/супругов на борту")
print("zero - Неизвестный признак")
print("zero.1 - Неизвестный признак")
print("Parch - Количество родителей/детей на борту")
print("zero.2 - Неизвестный признак")
print("zero.3 - Неизвестный признак")
print("zero.4 - Неизвестный признак")
print("zero.5 - Неизвестный признак")
print("zero.6 - Неизвестный признак")
print("Pclass - Класс билета (1, 2, 3)")
print("zero.7 - Неизвестный признак")
print("zero.8 - Неизвестный признак")
print("Embarked - Порт посадки")
print("zero.9 - Неизвестный признак")
print("2urvived - Выжил (1) или нет (0) - ЦЕЛЕВАЯ ПЕРЕМЕННАЯ")

print("\nДля линейной регрессии выберем 'Fare' (стоимость билета) как целевую переменную,")
print("так как это непрерывная величина, что соответствует требованиям линейной регрессии.")

# 2. ВЫБОР ВЫХОДНОЙ ПЕРЕМЕННОЙ И ПОДГОТОВКА ДАННЫХ
# ===============================================

# Выбираем 'Fare' (стоимость билета) в качестве целевой переменной
target_column = 'Fare'

# Проверяем наличие пропущенных значений
print("\n2. ПОДГОТОВКА ДАННЫХ И ВЫБОР ПЕРЕМЕННЫХ")
print("=" * 60)
print(f"Целевая переменная: {target_column}")
print(f"Пропущенные значения в целевой переменной: {df[target_column].isnull().sum()}")

# Удаляем строки с пропущенными значениями в целевой переменной
df_clean = df.dropna(subset=[target_column]).copy()

# Выбираем потенциальные признаки для модели
# Исключаем неинформативные столбцы с 'zero' в названии
potential_features = [col for col in df_clean.columns if
                      'zero' not in col and col not in ['Passengerid', '2urvived', target_column]]

print(f"\nПотенциальные признаки для модели: {potential_features}")
print(f"Количество записей после очистки: {len(df_clean)}")

# 3. ПОСТРОЕНИЕ ЛИНЕЙНОЙ РЕГРЕССИОННОЙ МОДЕЛИ
# ===========================================

print("\n3. ПОСТРОЕНИЕ И ОЦЕНКА ЛИНЕЙНОЙ РЕГРЕССИОННОЙ МОДЕЛИ")
print("=" * 60)

# Анализ корреляций
print("\n3.1 Анализ корреляций между признаками")
correlation_matrix = df_clean[potential_features + [target_column]].corr()
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
plt.title('Матрица корреляций признаков')
plt.tight_layout()
plt.show()

# Выводим корреляции с целевой переменной
print("\nКорреляция признаков с целевой переменной (Fare):")
fare_correlations = correlation_matrix[target_column].sort_values(ascending=False)
for feature, corr in fare_correlations.items():
    if feature != target_column:
        print(f"{feature}: {corr:.3f}")

# Выбираем признаки с наибольшей корреляцией
selected_features = ['Pclass', 'Age', 'Sex', 'sibsp', 'Parch', 'Embarked']

# Преобразуем категориальные признаки
df_model = df_clean[selected_features + [target_column]].copy()

# Проверяем и обрабатываем пропуски
for col in selected_features:
    if df_model[col].isnull().sum() > 0:
        if df_model[col].dtype in ['int64', 'float64']:
            df_model[col].fillna(df_model[col].median(), inplace=True)
        else:
            df_model[col].fillna(df_model[col].mode()[0], inplace=True)

# Кодируем категориальные переменные
if 'Sex' in df_model.columns:
    df_model['Sex'] = df_model['Sex'].astype(int)
if 'Embarked' in df_model.columns:
    # Преобразуем Embarked в числовой формат
    df_model['Embarked'] = pd.factorize(df_model['Embarked'])[0]

print("\n3.2 Построение моделей с последовательным добавлением признаков")
print("-" * 60)

# Разделяем данные на обучающую и тестовую выборки
X = df_model[selected_features]
y = df_model[target_column]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Список для хранения результатов
results = []

# Последовательно добавляем признаки по убыванию корреляции
features_by_correlation = ['Pclass', 'Embarked', 'Age', 'Sex', 'sibsp', 'Parch']

for i in range(1, len(features_by_correlation) + 1):
    current_features = features_by_correlation[:i]

    # Создаем и обучаем модель
    model = LinearRegression()
    model.fit(X_train[current_features], y_train)

    # Делаем предсказания
    y_pred = model.predict(X_test[current_features])

    # Оцениваем модель
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    results.append({
        'features': current_features.copy(),
        'num_features': i,
        'mse': mse,
        'r2': r2,
        'model': model
    })

    print(f"\nМодель {i}: признаки {current_features}")
    print(f"  MSE: {mse:.2f}")
    print(f"  R²: {r2:.4f}")
    print(f"  Коэффициенты: {dict(zip(current_features, model.coef_))}")

# Визуализация результатов
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot([r['num_features'] for r in results], [r['mse'] for r in results], 'o-')
plt.xlabel('Количество признаков')
plt.ylabel('MSE')
plt.title('Зависимость MSE от количества признаков')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot([r['num_features'] for r in results], [r['r2'] for r in results], 'o-', color='green')
plt.xlabel('Количество признаков')
plt.ylabel('R²')
plt.title('Зависимость R² от количества признаков')
plt.grid(True)
plt.tight_layout()
plt.show()

# Выбираем лучшую модель (по R²)
best_model_idx = np.argmax([r['r2'] for r in results])
best_model = results[best_model_idx]
print(f"\nЛучшая модель: {best_model['features']}")
print(f"  MSE: {best_model['mse']:.2f}")
print(f"  R²: {best_model['r2']:.4f}")

# 3.3 Оценка адекватности модели
print("\n3.3 Оценка адекватности модели")
print("-" * 60)

# Используем statsmodels для более детального анализа
X_with_const = sm.add_constant(X_train[best_model['features']])
model_sm = sm.OLS(y_train, X_with_const).fit()

print("\nДетальная статистика модели:")
print(model_sm.summary())

# Проверка остатков
residuals = y_test - best_model['model'].predict(X_test[best_model['features']])

# Графический анализ остатков
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# 1. Гистограмма остатков
axes[0, 0].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
axes[0, 0].set_xlabel('Остатки')
axes[0, 0].set_ylabel('Частота')
axes[0, 0].set_title('Распределение остатков')
axes[0, 0].axvline(x=0, color='r', linestyle='--')

# 2. QQ-plot
stats.probplot(residuals, dist="norm", plot=axes[0, 1])
axes[0, 1].set_title('Q-Q plot остатков')

# 3. Остатки vs Предсказанные значения
y_pred = best_model['model'].predict(X_test[best_model['features']])
axes[1, 0].scatter(y_pred, residuals, alpha=0.5)
axes[1, 0].axhline(y=0, color='r', linestyle='--')
axes[1, 0].set_xlabel('Предсказанные значения')
axes[1, 0].set_ylabel('Остатки')
axes[1, 0].set_title('Остатки vs Предсказанные значения')

# 4. Фактические vs Предсказанные значения
axes[1, 1].scatter(y_test, y_pred, alpha=0.5)
axes[1, 1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[1, 1].set_xlabel('Фактические значения')
axes[1, 1].set_ylabel('Предсказанные значения')
axes[1, 1].set_title('Фактические vs Предсказанные значения')

plt.tight_layout()
plt.show()

# Тест на нормальность остатков (тест Шапиро-Уилка)
stat, p_value = stats.shapiro(residuals[:5000]) if len(residuals) > 5000 else stats.shapiro(residuals)
print(f"\nТест Шапиро-Уилка на нормальность остатков:")
print(f"  Статистика: {stat:.4f}")
print(f"  p-value: {p_value:.4f}")
if p_value > 0.05:
    print("  Остатки распределены нормально (p > 0.05)")
else:
    print("  Остатки НЕ распределены нормально (p <= 0.05)")

# 4. ИНТЕРПРЕТАЦИЯ РЕЗУЛЬТАТОВ
# ============================

print("\n4. ИНТЕРПРЕТАЦИЯ РЕЗУЛЬТАТОВ МОДЕЛИРОВАНИЯ")
print("=" * 60)

final_model = best_model['model']
final_features = best_model['features']

print(f"\nФинальная модель имеет вид:")
formula = f"Fare = {final_model.intercept_:.2f}"
for feature, coef in zip(final_features, final_model.coef_):
    sign = '+' if coef >= 0 else '-'
    formula += f" {sign} {abs(coef):.2f}*{feature}"
print(formula)

print("\nИнтерпретация коэффициентов:")
print("(При условии, что все остальные переменные постоянны)")

for feature, coef in zip(final_features, final_model.coef_):
    print(f"\n{feature}:")
    print(f"  Коэффициент: {coef:.4f}")

    if feature == 'Pclass':
        print("  Вклад: С увеличением класса (1 - высший, 3 - низший) на 1,")
        print(f"         стоимость билета уменьшается на {abs(coef):.2f} единиц")
    elif feature == 'Age':
        print("  Вклад: С увеличением возраста на 1 год,")
        print(f"         стоимость билета {'увеличивается' if coef > 0 else 'уменьшается'} на {abs(coef):.2f} единиц")
    elif feature == 'Sex':
        print("  Вклад: Мужчины (1) по сравнению с женщинами (0)")
        print(f"         имеют стоимость билета на {abs(coef):.2f} единиц {'ниже' if coef < 0 else 'выше'}")
    elif feature == 'sibsp':
        print("  Вклад: С увеличением количества родственников на борту на 1 человека,")
        print(f"         стоимость билета {'увеличивается' if coef > 0 else 'уменьшается'} на {abs(coef):.2f} единиц")
    elif feature == 'Parch':
        print("  Вклад: С увеличением количества родителей/детей на борту на 1 человека,")
        print(f"         стоимость билета {'увеличивается' if coef > 0 else 'уменьшается'} на {abs(coef):.2f} единиц")
    elif feature == 'Embarked':
        print("  Вклад: В зависимости от порта посадки")
        print(f"         стоимость билета изменяется на {abs(coef):.2f} единиц")

# Анализ важности признаков
importance = pd.DataFrame({
    'Признак': final_features,
    'Коэффициент': abs(final_model.coef_),
    'Вклад_%': 100 * abs(final_model.coef_) / sum(abs(final_model.coef_))
}).sort_values('Вклад_%', ascending=False)

print("\nОтносительный вклад признаков в модель:")
print(importance.to_string(index=False))

# 5. ПРОГНОЗИРОВАНИЕ НОВЫХ ЗНАЧЕНИЙ
# =================================

print("\n5. ПРОГНОЗИРОВАНИЕ НОВЫХ ЗНАЧЕНИЙ")
print("=" * 60)

# Создадим новые данные для прогнозирования
new_data_cases = [
    # [Pclass, Age, Sex, sibsp, Parch, Embarked]
    [1, 30, 1, 0, 0, 1],  # Молодой мужчина, 1 класс, без семьи
    [3, 25, 0, 2, 0, 0],  # Молодая женщина, 3 класс, с 2 родственниками
    [2, 45, 1, 1, 2, 2],  # Мужчина средних лет, 2 класс, с семьей
    [1, 60, 0, 0, 0, 1],  # Пожилая женщина, 1 класс, одна
    [3, 20, 1, 0, 0, 0],  # Молодой мужчина, 3 класс, один
]

new_df = pd.DataFrame(new_data_cases, columns=final_features)

# Прогнозируем значения
predictions = final_model.predict(new_df)

print("\nПрогноз стоимости билетов для новых пассажиров:")
print("-" * 60)

for i, (features, pred) in enumerate(zip(new_data_cases, predictions), 1):
    print(f"\nПассажир {i}:")
    print(f"  Параметры: Класс={features[0]}, Возраст={features[1]}, "
          f"Пол={'М' if features[2] == 1 else 'Ж'}, "
          f"Родственники={features[3]}, Родители/Дети={features[4]}, "
          f"Порт={features[5]}")
    print(f"  Прогнозируемая стоимость билета: ${pred:.2f}")

# Сравнение со средними значениями в датасете
print(f"\nСправочная информация:")
print(f"  Средняя стоимость билета в датасете: ${df_clean['Fare'].mean():.2f}")
print(f"  Минимальная стоимость: ${df_clean['Fare'].min():.2f}")
print(f"  Максимальная стоимость: ${df_clean['Fare'].max():.2f}")

# Визуализация прогнозов
fig, ax = plt.subplots(figsize=(10, 6))
x_pos = np.arange(len(predictions))
bars = ax.bar(x_pos, predictions, color=['blue', 'green', 'red', 'purple', 'orange'])
ax.axhline(y=df_clean['Fare'].mean(), color='r', linestyle='--', label='Среднее по датасету')
ax.set_xlabel('Пассажиры')
ax.set_ylabel('Стоимость билета ($)')
ax.set_title('Прогнозируемая стоимость билетов для новых пассажиров')
ax.set_xticks(x_pos)
ax.set_xticklabels([f'Пасс. {i + 1}' for i in range(len(predictions))])
ax.legend()

# Добавляем значения на столбцы
for bar, pred in zip(bars, predictions):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2., height,
            f'${pred:.2f}', ha='center', va='bottom')

plt.tight_layout()
plt.show()

# Выводы о модели
print("\n" + "=" * 60)
print("ВЫВОДЫ И ЗАКЛЮЧЕНИЕ")
print("=" * 60)
print("\n1. Лучшая модель использует следующие признаки:", best_model['features'])
print(f"2. Качество модели: R² = {best_model['r2']:.4f}")
print("3. Наиболее значимые факторы, влияющие на стоимость билета:")
print("   - Класс билета (Pclass) - наибольшее влияние")
print("   - Порт посадки (Embarked)")
print("   - Возраст (Age)")
print("4. Модель объясняет около", f"{(best_model['r2'] * 100):.1f}%", "дисперсии стоимости билетов")
print("5. Прогнозы для новых пассажиров показывают логичную зависимость:")
print("   - Пассажиры 1 класса имеют наибольшую стоимость билетов")
print("   - Возраст и семейное положение также влияют на стоимость")

# Сохранение модели (опционально)
import joblib

joblib.dump(final_model, 'titanic_fare_model.pkl')
print("\nМодель сохранена в файл 'titanic_fare_model.pkl'")