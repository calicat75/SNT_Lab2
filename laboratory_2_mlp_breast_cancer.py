
# ============================================================
# ЛАБОРАТОРНАЯ РАБОТА № 2
# Обучение многослойного персептрона (MLP)
# Задача: классификация опухолей молочной железы
# ============================================================


# 1. ИМПОРТ БИБЛИОТЕК
# ------------------------------------------------------------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    log_loss
)


# 2. ЗАГРУЗКА И ПЕРВИЧНЫЙ АНАЛИЗ ДАННЫХ
# ------------------------------------------------------------

data = pd.read_csv("breast-cancer.csv")

print("Первые 5 строк датасета:")
print(data.head())

print("\nРазмер датасета:")
print(data.shape)

print("\nИнформация о датасете:")
print(data.info())

print("\nКоличество пропущенных значений:")
print(data.isnull().sum().sum())

print("\nКоличество объектов каждого класса:")
print(data["diagnosis"].value_counts())


# 3. ВИЗУАЛИЗАЦИЯ РАСПРЕДЕЛЕНИЯ КЛАССОВ
# ------------------------------------------------------------

plt.figure(figsize=(7, 5))

sns.countplot(
    data=data,
    x="diagnosis"
)

plt.title("Распределение классов опухолей")
plt.xlabel("Класс опухоли")
plt.ylabel("Количество объектов")
plt.grid(axis="y")

plt.show()


# 4. ПОДГОТОВКА ДАННЫХ
# ------------------------------------------------------------

# Удаляем идентификатор объекта
data = data.drop(columns=["id"])

# Разделяем признаки и правильные ответы
X = data.drop(columns=["diagnosis"])

Y = data["diagnosis"].map({
    "B": 0,
    "M": 1
})

print("\nРазмер X:", X.shape)
print("Размер Y:", Y.shape)

print("\nРаспределение целевых классов:")
print(Y.value_counts().sort_index())


# 5. РАЗДЕЛЕНИЕ НА ОБУЧАЮЩУЮ И ТЕСТОВУЮ ВЫБОРКИ
# ------------------------------------------------------------

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42,
    stratify=Y
)

print("\nРазмер обучающей выборки:", X_train.shape)
print("Размер тестовой выборки:", X_test.shape)


# 6. АНАЛИЗ КОРРЕЛЯЦИЙ
# ------------------------------------------------------------

train_data = X_train.copy()
train_data["diagnosis"] = Y_train

correlations = train_data.corr()["diagnosis"].drop("diagnosis")

correlations = correlations.reindex(
    correlations.abs().sort_values(ascending=False).index
)

plt.figure(figsize=(12, 8))

correlations.plot(kind="bar")

plt.title("Корреляция признаков с классом опухоли")
plt.xlabel("Признаки")
plt.ylabel("Коэффициент корреляции")
plt.xticks(rotation=70, ha="right")
plt.grid(axis="y")
plt.tight_layout()

plt.show()


# 7. МАСШТАБИРОВАНИЕ ДАННЫХ
# ------------------------------------------------------------

scaler = StandardScaler()

# Находим параметры масштабирования только по обучающей выборке
X_train_scaled = scaler.fit_transform(X_train)

# Применяем те же параметры к тестовой выборке
X_test_scaled = scaler.transform(X_test)

print("\nПример признаков после масштабирования:")
print(X_train_scaled[:5])


# 8. СОЗДАНИЕ И ОБУЧЕНИЕ НЕЙРОННОЙ СЕТИ
# ------------------------------------------------------------

mlp = MLPClassifier(
    hidden_layer_sizes=(32, 16),
    activation="relu",
    solver="adam",
    batch_size=32,
    learning_rate_init=0.001,
    max_iter=1000,
    early_stopping=True,
    validation_fraction=0.15,
    n_iter_no_change=30,
    random_state=42
)

print("\nНачало обучения нейронной сети...")

mlp.fit(X_train_scaled, Y_train)

print("Обучение завершено!")

print("Количество эпох:", mlp.n_iter_)
print("Размер батча:", mlp.batch_size)
print("Лучшая точность на валидационной выборке:",
      mlp.best_validation_score_)


# 9. ГРАФИК ИЗМЕНЕНИЯ ФУНКЦИИ ПОТЕРЬ
# ------------------------------------------------------------

plt.figure(figsize=(10, 5))

plt.plot(
    mlp.loss_curve_,
    label="Обучающая выборка"
)

plt.title("Изменение функции потерь при обучении MLP")
plt.xlabel("Эпоха")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.show()


# 10. ГРАФИК ТОЧНОСТИ НА ВАЛИДАЦИОННОЙ ВЫБОРКЕ
# ------------------------------------------------------------

plt.figure(figsize=(10, 5))

plt.plot(
    mlp.validation_scores_,
    label="Validation Accuracy"
)

plt.title("Изменение точности на валидационной выборке")
plt.xlabel("Эпоха")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.show()


# 11. ПОЛУЧЕНИЕ ПРЕДСКАЗАНИЙ
# ------------------------------------------------------------

Y_train_pred = mlp.predict(X_train_scaled)
Y_test_pred = mlp.predict(X_test_scaled)

Y_train_proba = mlp.predict_proba(X_train_scaled)
Y_test_proba = mlp.predict_proba(X_test_scaled)


# 12. ОЦЕНКА КАЧЕСТВА МОДЕЛИ
# ------------------------------------------------------------

train_accuracy = accuracy_score(Y_train, Y_train_pred)
test_accuracy = accuracy_score(Y_test, Y_test_pred)

train_precision = precision_score(Y_train, Y_train_pred)
test_precision = precision_score(Y_test, Y_test_pred)

train_recall = recall_score(Y_train, Y_train_pred)
test_recall = recall_score(Y_test, Y_test_pred)

train_f1 = f1_score(Y_train, Y_train_pred)
test_f1 = f1_score(Y_test, Y_test_pred)

train_loss = log_loss(Y_train, Y_train_proba)
test_loss = log_loss(Y_test, Y_test_proba)

print("\n========== РЕЗУЛЬТАТЫ ОБУЧЕНИЯ ==========")

print(f"Точность на обучающей выборке: {train_accuracy:.4f}")
print(f"Точность на тестовой выборке: {test_accuracy:.4f}")

print(f"Precision: {test_precision:.4f}")
print(f"Recall: {test_recall:.4f}")
print(f"F1-score: {test_f1:.4f}")

print(f"Loss на обучающей выборке: {train_loss:.5f}")
print(f"Loss на тестовой выборке: {test_loss:.5f}")

print("\nОтчет о классификации:")
print(
    classification_report(
        Y_test,
        Y_test_pred,
        target_names=["Benign", "Malignant"]
    )
)


# 13. МАТРИЦА ОШИБОК
# ------------------------------------------------------------

cm = confusion_matrix(
    Y_test,
    Y_test_pred,
    labels=[0, 1]
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Benign", "Malignant"]
)

fig, ax = plt.subplots(figsize=(7, 6))

disp.plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

plt.title("Матрица ошибок нейронной сети MLP")
plt.show()


# 14. АНАЛИЗ НЕПРАВИЛЬНЫХ ПРЕДСКАЗАНИЙ
# ------------------------------------------------------------

results = X_test.copy()

results["Истинный класс"] = Y_test
results["Предсказанный класс"] = Y_test_pred

results["Истинный класс"] = results["Истинный класс"].map({
    0: "Benign",
    1: "Malignant"
})

results["Предсказанный класс"] = results["Предсказанный класс"].map({
    0: "Benign",
    1: "Malignant"
})

errors = results[
    results["Истинный класс"] != results["Предсказанный класс"]
]

print("\nКоличество неправильных предсказаний:", len(errors))

print("\nПримеры неправильно классифицированных объектов:")

print(
    errors[
        [
            "radius_mean",
            "texture_mean",
            "perimeter_mean",
            "area_mean",
            "Истинный класс",
            "Предсказанный класс"
        ]
    ].head(10)
)


# 15. АНАЛИЗ АРХИТЕКТУРЫ И ВЕСОВ СЕТИ
# ------------------------------------------------------------

print("\n========== АРХИТЕКТУРА СЕТИ ==========")

print(
    "Архитектура:",
    [
        mlp.n_features_in_,
        *mlp.hidden_layer_sizes,
        mlp.n_outputs_
    ]
)

print("Количество слоев:", mlp.n_layers_)

weights_count = 0
bias_count = 0

for i, weights in enumerate(mlp.coefs_):

    print(
        f"Матрица весов {i + 1}:",
        weights.shape
    )

    weights_count += weights.size


for i, biases in enumerate(mlp.intercepts_):

    print(
        f"Вектор смещений {i + 1}:",
        biases.shape
    )

    bias_count += biases.size


print("Количество весов:", weights_count)
print("Количество смещений:", bias_count)

print(
    "Всего обучаемых параметров:",
    weights_count + bias_count
)


# 16. СРАВНЕНИЕ ADAM И SGD С MOMENTUM
# ------------------------------------------------------------

mlp_sgd = MLPClassifier(
    hidden_layer_sizes=(32, 16),
    activation="relu",
    solver="sgd",
    learning_rate="adaptive",
    learning_rate_init=0.01,
    momentum=0.9,
    nesterovs_momentum=True,
    batch_size=32,
    max_iter=1000,
    early_stopping=True,
    validation_fraction=0.15,
    n_iter_no_change=30,
    random_state=42
)

print("\nОбучение второй сети с SGD и Momentum...")

mlp_sgd.fit(X_train_scaled, Y_train)

sgd_test_accuracy = accuracy_score(
    Y_test,
    mlp_sgd.predict(X_test_scaled)
)

adam_test_accuracy = test_accuracy

print("\n========== СРАВНЕНИЕ ОПТИМИЗАТОРОВ ==========")

print(f"Adam: {adam_test_accuracy:.4f}")
print(f"SGD + Momentum: {sgd_test_accuracy:.4f}")

print("Эпох Adam:", mlp.n_iter_)
print("Эпох SGD + Momentum:", mlp_sgd.n_iter_)


# 17. ГРАФИК СРАВНЕНИЯ ФУНКЦИЙ ПОТЕРЬ
# ------------------------------------------------------------

plt.figure(figsize=(10, 5))

plt.plot(
    mlp.loss_curve_,
    label="Adam"
)

plt.plot(
    mlp_sgd.loss_curve_,
    label="SGD + Momentum"
)

plt.title("Сравнение методов оптимизации")
plt.xlabel("Эпоха")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.show()


print("\nЛАБОРАТОРНАЯ РАБОТА ЗАВЕРШЕНА!")