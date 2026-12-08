import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET = "annual_medical_cost"
RANDOM_STATE = 42

# Эти столбцы исключены, поскольку содержат идентификаторы либо информацию,
# которая может прямо или косвенно раскрывать целевую переменную.
LEAK_COLUMNS = {
    "person_id",
     "total_claims_paid",
    "avg_claim_amount",
    "claims_count",
    "risk_score",
    "is_high_risk",
}

RIDGE_ALPHAS = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]


def get_feature_columns(data):
    """Разделяет допустимые признаки на числовые и категориальные."""
    excluded = LEAK_COLUMNS | {TARGET}

    numeric_columns = [
        col for col in data.select_dtypes(include=np.number).columns
        if col not in excluded
    ]
    categorical_columns = [
        col for col in data.select_dtypes(include=["object", "category", "bool"]).columns
        if col not in excluded
    ]

    return numeric_columns, categorical_columns


def make_preprocessor(numeric_columns, categorical_columns):
    """Создаёт препроцессор, обучаемый только на обучающей выборке."""
    transformers = []

    if numeric_columns:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    if categorical_columns:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=1.0,
    )


def model_score(X_train, y_train, X_valid, y_valid, selected):
    """Оценивает подмножество признаков на валидационной части."""
    if len(selected) == 0:
        return -1.0

    model = Ridge(alpha=1.0)
    model.fit(X_train[:, selected], y_train)
    prediction = model.predict(X_valid[:, selected])
    return r2_score(y_valid, prediction)


def add_del(X_train, y_train, X_valid, y_valid):
    """Последовательный отбор Add-Del без фиксированного лимита признаков."""
    selected = []
    available = list(range(X_train.shape[1]))
    best_score = -np.inf

    while available:
        best_feature = None
        new_score = best_score

        for feature in available:
            score = model_score(
                X_train, y_train, X_valid, y_valid,
                selected + [feature]
            )
            if score > new_score + 1e-8:
                new_score = score
                best_feature = feature

        if best_feature is None:
            break

        selected.append(best_feature)
        available.remove(best_feature)
        best_score = new_score

        # Проверяем, не улучшится ли качество после удаления признака.
        changed = True
        while changed and len(selected) > 1:
            changed = False
            for feature in selected.copy():
                candidate = [item for item in selected if item != feature]
                score = model_score(
                    X_train, y_train, X_valid, y_valid, candidate
                )
                if score > best_score + 1e-8:
                    selected.remove(feature)
                    available.append(feature)
                    best_score = score
                    changed = True
                    break

    return selected


def genetic_algorithm(
    X_train, y_train, X_valid, y_valid,
    population_size=12, generations=8
):
    """Генетический отбор; число активных признаков не ограничивается."""
    rng = np.random.default_rng(RANDOM_STATE)
    number_of_features = X_train.shape[1]
    cache = {}

    def fix_chromosome(chromosome):
        chromosome = chromosome.copy()
        if not chromosome.any():
            chromosome[rng.integers(number_of_features)] = 1
        return chromosome

    def fitness(chromosome):
        key = tuple(chromosome)
        if key not in cache:
            selected = np.flatnonzero(chromosome)
            score = model_score(
                X_train, y_train, X_valid, y_valid, selected
            )
            # Небольшой штраф помогает предпочесть более компактный набор
            # при практически одинаковом качестве.
            cache[key] = score - 0.0005 * len(selected)
        return cache[key]

    population = []
    for _ in range(population_size):
        chromosome = np.zeros(number_of_features, dtype=int)
        count = rng.integers(1, number_of_features + 1)
        chromosome[rng.choice(number_of_features, count, replace=False)] = 1
        population.append(chromosome)

    best_chromosome = population[0].copy()
    best_fitness = -np.inf

    for generation in range(generations):
        scores = [fitness(chromosome) for chromosome in population]
        order = np.argsort(scores)[::-1]

        if scores[order[0]] > best_fitness:
            best_fitness = scores[order[0]]
            best_chromosome = population[order[0]].copy()

        print(
            f"Поколение {generation + 1}/{generations}: "
            f"лучшая приспособленность = {best_fitness:.4f}"
        )

        new_population = [
            population[order[0]].copy(),
            population[order[1]].copy(),
        ]

        while len(new_population) < population_size:
            def tournament():
                candidates = rng.choice(len(population), 3, replace=False)
                winner = max(candidates, key=lambda idx: scores[idx])
                return population[winner]

            parent1 = tournament()
            parent2 = tournament()

            mask = rng.random(number_of_features) < 0.5
            child = np.where(mask, parent1, parent2)

            mutation_mask = rng.random(number_of_features) < (
                1.0 / number_of_features
            )
            child[mutation_mask] = 1 - child[mutation_mask]
            new_population.append(fix_chromosome(child))

        population = new_population

    return np.flatnonzero(best_chromosome).tolist()


def ridge_selection(X_train, y_train):
    """Встроенный отбор признаков по коэффициентам Ridge."""
    selector_model = Ridge(alpha=1.0)
    selector = SelectFromModel(selector_model, threshold="mean")
    selector.fit(X_train, y_train)

    selected = np.flatnonzero(selector.get_support()).tolist()
    if not selected:
        coefficients = np.abs(selector.estimator_.coef_)
        selected = [int(np.argmax(coefficients))]

    return selected


def tune_ridge_alpha(X_train, y_train, selected, tune_sample_size=60000):
    """Подбирает alpha только на обучающей выборке с помощью 3-fold CV."""
    rng = np.random.default_rng(RANDOM_STATE)
    sample_size = min(tune_sample_size, X_train.shape[0])
    sample_indices = rng.choice(X_train.shape[0], sample_size, replace=False)

    X_tune = X_train[sample_indices][:, selected]
    y_tune = y_train[sample_indices]

    tuner = RidgeCV(
        alphas=RIDGE_ALPHAS,
        cv=3,
        scoring="r2",
    )
    tuner.fit(X_tune, y_tune)
    return float(tuner.alpha_)


def evaluate(
    selection_method, selected, X_train, y_train, X_test, y_test,
    tune_sample_size
):
    """Сравнивает LinearRegression и Ridge на одном наборе признаков."""
    if not selected:
        raise ValueError(f"{selection_method} не выбрал ни одного признака.")

    X_train_selected = X_train[:, selected]
    X_test_selected = X_test[:, selected]

    results = []
    predictions = {}

    models = [
        ("LinearRegression", LinearRegression()),
    ]

    best_alpha = tune_ridge_alpha(
        X_train, y_train, selected, tune_sample_size
    )
    models.append((f"Ridge (alpha={best_alpha:g})", Ridge(alpha=best_alpha)))

    for model_name, model in models:
        model.fit(X_train_selected, y_train)
        prediction = model.predict(X_test_selected)

        result = {
            "Метод отбора": selection_method,
            "Регрессионная модель": model_name,
            "Количество признаков": len(selected),
            "MAE": mean_absolute_error(y_test, prediction),
            "RMSE": np.sqrt(mean_squared_error(y_test, prediction)),
            "R2": r2_score(y_test, prediction),
        }
        results.append(result)
        predictions[f"{selection_method} + {model_name}"] = prediction

    return results, predictions


def main():
    parser = argparse.ArgumentParser(
        description="Сравнение LinearRegression и Ridge с тремя методами отбора."
    )
    parser.add_argument(
        "--data",
        default="medical_insurance_700k (1).csv",
        help="Путь к CSV-файлу.",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=12000,
        help="Количество обучающих строк для поиска признаков.",
    )
    parser.add_argument(
        "--ridge-tune-sample",
        type=int,
        default=60000,
        help="Количество строк для подбора alpha у Ridge.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Не показывать графики.",
    )
    args = parser.parse_args()

    print("Загрузка данных...")
    data = pd.read_csv(args.data, low_memory=False)
    data = data.drop_duplicates().copy()
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    data = data.dropna(subset=[TARGET]).reset_index(drop=True)

    numeric_columns, categorical_columns = get_feature_columns(data)
    if not numeric_columns and not categorical_columns:
        raise ValueError("После исключения целевых и утечечных столбцов признаков нет.")

    print(f"Размер датасета: {data.shape[0]:,} строк, {data.shape[1]} столбцов")
    print(f"Числовых признаков: {len(numeric_columns)}")
    print(f"Категориальных признаков: {len(categorical_columns)}")

    # Сначала отделяем тестовую выборку. Она не участвует ни в отборе,
    # ни в подборе гиперпараметров.
    train_index, test_index = train_test_split(
        data.index,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )

    X_train_raw = data.loc[train_index, numeric_columns + categorical_columns]
    X_test_raw = data.loc[test_index, numeric_columns + categorical_columns]
    y_train = data.loc[train_index, TARGET].to_numpy(dtype=float)
    y_test = data.loc[test_index, TARGET].to_numpy(dtype=float)

    print("\nОбучение преобразования признаков...")
    preprocessor = make_preprocessor(numeric_columns, categorical_columns)
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        feature_names = np.array(
            [f"feature_{i}" for i in range(X_train.shape[1])]
        )

    print("Размер обучающей матрицы:", X_train.shape)
    print("Размер тестовой матрицы:", X_test.shape)

    # Отбор признаков выполняется только на части обучающей выборки.
    rng = np.random.default_rng(RANDOM_STATE)
    sample_size = min(args.sample, X_train.shape[0])
    sample_indices = rng.choice(X_train.shape[0], sample_size, replace=False)

    X_sample = X_train[sample_indices]
    y_sample = y_train[sample_indices]

    X_search, X_valid, y_search, y_valid = train_test_split(
        X_sample,
        y_sample,
        test_size=0.25,
        random_state=RANDOM_STATE,
    )

    print("\nЗапуск Add-Del...")
    add_selected = add_del(X_search, y_search, X_valid, y_valid)
    print("Add-Del выбрал признаков:", len(add_selected))

    print("\nЗапуск генетического алгоритма...")
    genetic_selected = genetic_algorithm(
        X_search, y_search, X_valid, y_valid
    )
    print("Генетический алгоритм выбрал признаков:", len(genetic_selected))

    print("\nЗапуск отбора Ridge L2...")
    ridge_selected = ridge_selection(X_search, y_search)
    print("Ridge L2 выбрал признаков:", len(ridge_selected))

    selected_features = {
        "Add-Del": add_selected,
        "Genetic": genetic_selected,
        "Ridge L2": ridge_selected,
    }

    all_results = []
    all_predictions = {}

    print("\nОбучение итоговых регрессионных моделей...")
    for selection_name, selected in selected_features.items():
        results, predictions = evaluate(
            selection_name,
            selected,
            X_train,
            y_train,
            X_test,
            y_test,
            args.ridge_tune_sample,
        )
        all_results.extend(results)
        all_predictions.update(predictions)

        print(f"\n{selection_name}:")
        for result in results:
            print(
                f"  {result['Регрессионная модель']}: "
                f"R2={result['R2']:.4f}, "
                f"MAE={result['MAE']:.2f}, "
                f"RMSE={result['RMSE']:.2f}"
            )

    results_frame = pd.DataFrame(all_results).sort_values(
        "R2", ascending=False
    )
    print("\nИтоговое сравнение:")
    print(results_frame.round(4).to_string(index=False))

    results_frame.to_csv(
        "model_comparison_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nВыбранные признаки:")
    for method, indices in selected_features.items():
        print(f"\n{method} ({len(indices)} признаков):")
        for index in indices:
            print("-", feature_names[index])

    if not args.no_plots:
        plt.figure(figsize=(10, 5))
        labels = [
            f"{row['Метод отбора']}\\n{row['Регрессионная модель']}"
            for _, row in results_frame.iterrows()
        ]
        plt.bar(labels, results_frame["R2"])
        plt.ylabel("R2")
        plt.title("Сравнение моделей на тестовой выборке")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.show()

        best_name = results_frame.iloc[0]["Метод отбора"] + " + " + (
            results_frame.iloc[0]["Регрессионная модель"]
        )
        best_prediction = all_predictions[best_name]

        plt.figure(figsize=(6, 6))
        plt.scatter(y_test, best_prediction, alpha=0.2, s=6)
        low = min(y_test.min(), best_prediction.min())
        high = max(y_test.max(), best_prediction.max())
        plt.plot([low, high], [low, high], "r--")
        plt.xlabel("Фактические расходы")
        plt.ylabel("Предсказанные расходы")
        plt.title("Лучшая модель: фактические и предсказанные значения")
        plt.tight_layout()
        plt.show()

    print("\nРезультаты сохранены в model_comparison_results.csv")


if __name__ == "__main__":
    main()
