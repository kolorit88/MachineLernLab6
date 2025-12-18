import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')

# 1. Загрузка файла
df = pd.read_csv('classification.csv')

# Проверяем наличие файла
print("Первые 5 строк данных:")
print(df.head())
print()

# 2. Расчет TP, FP, FN, TN
TP = ((df['true'] == 1) & (df['pred'] == 1)).sum()
FP = ((df['true'] == 0) & (df['pred'] == 1)).sum()
FN = ((df['true'] == 1) & (df['pred'] == 0)).sum()
TN = ((df['true'] == 0) & (df['pred'] == 0)).sum()

print("Таблица ошибок классификации:")
print(f"TP (True Positive): {TP}")
print(f"FP (False Positive): {FP}")
print(f"FN (False Negative): {FN}")
print(f"TN (True Negative): {TN}")
print()

# 3. Расчет метрик качества
accuracy = accuracy_score(df['true'], df['pred'])
precision = precision_score(df['true'], df['pred'])
recall = recall_score(df['true'], df['pred'])
f1 = f1_score(df['true'], df['pred'])

print("Метрики качества классификатора:")
print(f"Accuracy (доля верно угаданных): {accuracy:.4f}")
print(f"Precision (точность): {precision:.4f}")
print(f"Recall (полнота): {recall:.4f}")
print(f"F-мера: {f1:.4f}")
print()

# Дополнительно: создание итоговой таблицы
metrics_df = pd.DataFrame({
    'Метрика': ['TP', 'FP', 'FN', 'TN', 'Accuracy', 'Precision', 'Recall', 'F1-score'],
    'Значение': [TP, FP, FN, TN, f'{accuracy:.4f}', f'{precision:.4f}', f'{recall:.4f}', f'{f1:.4f}']
})

print("Итоговая таблица:")
print(metrics_df.to_string(index=False))