import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Загрузка данных
df = pd.read_csv('Exam_Score_Prediction.csv')

# 2. Создание бинарной целевой переменной для классификации
# Предположим, экзамен сдан (1), если score >= 50, и не сдан (0) в противном случае.
threshold = 50
df['exam_passed'] = (df['exam_score'] >= threshold).astype(int)

# 3. Определение признаков (X) и целевой переменной (y)
X = df.drop(['exam_score', 'exam_passed', 'student_id'], axis=1) # Исключаем ненужные столбцы
y = df['exam_passed']

# 4. Разделение данных на обучающую и тестовую выборки (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 5. Предобработка данных: масштабирование числовых и кодирование категориальных признаков
# Определяем типы столбцов
numeric_features = ['age', 'study_hours', 'class_attendance', 'sleep_hours']
categorical_features = ['gender', 'course', 'internet_access', 'sleep_quality', 'study_method', 'facility_rating', 'exam_difficulty']

# Создаем преобразователи
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(drop='first', handle_unknown='ignore')

# Объединяем в колонный трансформер
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# 6. Создание пайплайна: предобработка + модель
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(random_state=42, max_iter=1000))
])

# 7. Обучение модели
model_pipeline.fit(X_train, y_train)

# 8. Прогноз на тестовой выборке и оценка качества
y_pred = model_pipeline.predict(X_test)
y_pred_proba = model_pipeline.predict_proba(X_test)[:, 1] # Вероятности класса 1 (сдал)

print("=== ОЦЕНКА КАЧЕСТВА МОДЕЛИ ===")
print(f"Accuracy (Точность): {accuracy_score(y_test, y_pred):.3f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Не сдал (0)', 'Сдал (1)']))

# 9. Визуализация матрицы ошибок
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Не сдал', 'Сдал'])
disp.plot(cmap='Blues')
plt.title('Матрица ошибок (Confusion Matrix)')
plt.show()

# (Опционально) Анализ важности признаков (коэффициенты логистической регрессии)
# Получаем имена фичей после OneHotEncoding
feature_names = (numeric_features +
                 list(model_pipeline.named_steps['preprocessor']
                      .named_transformers_['cat']
                      .get_feature_names_out(categorical_features)))

# Извлекаем коэффициенты модели
log_reg_model = model_pipeline.named_steps['classifier']
coefficients = log_reg_model.coef_[0]

# Создаем DataFrame для наглядности
coef_df = pd.DataFrame({'Признак': feature_names, 'Коэффициент': coefficients})
coef_df['Важность (abs)'] = np.abs(coef_df['Коэффициент'])
coef_df = coef_df.sort_values(by='Важность (abs)', ascending=False)

print("\n=== ТОП-10 ВАЖНЕЙШИХ ПРИЗНАКОВ ===")
print(coef_df.head(10).to_string(index=False))