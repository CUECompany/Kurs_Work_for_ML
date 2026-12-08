import numpy as np
import pandas as pd
import joblib
from pathlib import Path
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

LEAK_COLUMNS = {
    "person_id", "total_claims_paid", "avg_claim_amount",
    "claims_count", "risk_score", "is_high_risk",
}
RIDGE_ALPHAS = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]

def get_feature_columns(data):
    excluded = LEAK_COLUMNS | {TARGET}
    numeric = [c for c in data.select_dtypes(include=np.number).columns if c not in excluded]
    categorical = [c for c in data.select_dtypes(include=["object", "category", "bool"]).columns if c not in excluded]
    return numeric, categorical

def make_preprocessor(numeric_columns, categorical_columns):
    transformers = []
    if numeric_columns:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric_columns))
    if categorical_columns:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical_columns))
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=1.0)

def model_score(X_train, y_train, X_valid, y_valid, selected):
    if selected is None: return -1.0
    selected = np.asarray(selected).reshape(-1)
    if selected.size == 0: return -1.0
    selected = selected.astype(int, copy=False)
    model = Ridge(alpha=1.0)
    model.fit(X_train[:, selected], y_train)
    return float(r2_score(y_valid, model.predict(X_valid[:, selected])))

def add_del(X_train, y_train, X_valid, y_valid, log):
    selected = []
    available = list(range(X_train.shape[1]))
    best_score = -np.inf
    while available:
        best_feature = None
        new_score = best_score
        for feature in available:
            score = model_score(X_train, y_train, X_valid, y_valid, selected + [feature])
            if score > new_score + 1e-8:
                new_score, best_feature = score, feature
        if best_feature is None: break
        selected.append(best_feature)
        available.remove(best_feature)
        best_score = new_score
        
        changed = True
        while changed and len(selected) > 1:
            changed = False
            for feature in selected.copy():
                candidate = [item for item in selected if item != feature]
                score = model_score(X_train, y_train, X_valid, y_valid, candidate)
                if score > best_score + 1e-8:
                    selected.remove(feature)
                    available.append(feature)
                    best_score = score
                    changed = True
                    break
    log(f"Add-Del: выбрано {len(selected)} признаков")
    return selected

def genetic_algorithm(X_train, y_train, X_valid, y_valid, population_size=12, generations=8, log=lambda _: None):
    rng = np.random.default_rng(RANDOM_STATE)
    n_features = X_train.shape[1]
    cache = {}

    def fix_chromosome(chromosome):
        chromosome = chromosome.copy()
        if not chromosome.any():
            chromosome[rng.integers(n_features)] = 1
        return chromosome

    def fitness(chromosome):
        key = tuple(chromosome)
        if key not in cache:
            selected = np.flatnonzero(chromosome)
            score = model_score(X_train, y_train, X_valid, y_valid, selected)
            cache[key] = score - 0.0005 * len(selected)
        return cache[key]

    population = []
    for _ in range(population_size):
        chromosome = np.zeros(n_features, dtype=int)
        count = rng.integers(1, n_features + 1)
        chromosome[rng.choice(n_features, count, replace=False)] = 1
        population.append(chromosome)

    best_chromosome = population[0].copy()
    best_fitness = -np.inf
    for generation in range(generations):
        scores = [fitness(ch) for ch in population]
        order = np.argsort(scores)[::-1]
        if scores[order[0]] > best_fitness:
            best_fitness = scores[order[0]]
            best_chromosome = population[order[0]].copy()
        log(f"ГА: поколение {generation + 1}/{generations}, fitness={best_fitness:.4f}")

        new_population = [population[order[0]].copy(), population[order[1]].copy()]
        while len(new_population) < population_size:
            def tournament():
                candidates = rng.choice(len(population), 3, replace=False)
                return population[max(candidates, key=lambda idx: scores[idx])]
            
            parent1, parent2 = tournament(), tournament()
            mask = rng.random(n_features) < 0.5
            child = np.where(mask, parent1, parent2)
            mutation = rng.random(n_features) < (1.0 / n_features)
            child[mutation] = 1 - child[mutation]
            new_population.append(fix_chromosome(child))
        population = new_population
    return np.flatnonzero(best_chromosome).tolist()

def ridge_selection(X_train, y_train):
    selector = SelectFromModel(Ridge(alpha=1.0), threshold="mean")
    selector.fit(X_train, y_train)
    selected = np.flatnonzero(selector.get_support()).tolist()
    if not selected:
        selected = [int(np.argmax(np.abs(selector.estimator_.coef_)))]
    return selected

def tune_ridge_alpha(X_train, y_train, selected, tune_sample_size):
    rng = np.random.default_rng(RANDOM_STATE)
    n = min(tune_sample_size, X_train.shape[0])
    indices = rng.choice(X_train.shape[0], n, replace=False)
    tuner = RidgeCV(alphas=RIDGE_ALPHAS, cv=3, scoring="r2")
    tuner.fit(X_train[indices][:, selected], y_train[indices])
    return float(tuner.alpha_)

def run_analysis(csv_path, sample_size=12000, tune_sample_size=60000,
                 selected_methods=None, selected_models=None,
                 log=lambda *args: None, progress=lambda *args: None,
                 model_dir="saved_models"):
    
    available_methods = ("Add-Del", "Genetic", "Ridge L2")
    available_models = ("LinearRegression", "Ridge")
    selected_methods = list(available_methods if selected_methods is None else selected_methods)
    selected_models = list(available_models if selected_models is None else selected_models)
    selected_methods = [m for m in available_methods if m in selected_methods]
    selected_models = [m for m in available_models if m in selected_models]

    if not selected_methods: raise ValueError("Выберите хотя бы один алгоритм отбора.")
    if not selected_models: raise ValueError("Выберите хотя бы одну модель.")

    # Каталог моделей задаётся вызывающим интерфейсом.
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    log("Чтение CSV-файла…")
    data = pd.read_csv(csv_path, low_memory=False)
    if TARGET not in data.columns: raise ValueError(f"В CSV не найден столбец '{TARGET}'.")
    
    before = len(data)
    data = data.drop_duplicates().copy()
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    data = data.dropna(subset=[TARGET]).reset_index(drop=True)
    log(f"Строк загружено: {before:,}; после очистки: {len(data):,}")

    numeric, categorical = get_feature_columns(data)
    if not numeric and not categorical: raise ValueError("Не найдено признаков.")
    log(f"Числовых: {len(numeric)}; категориальных: {len(categorical)}")

    train_idx, test_idx = train_test_split(data.index, test_size=0.2, random_state=RANDOM_STATE)
    X_train_raw = data.loc[train_idx, numeric + categorical]
    X_test_raw = data.loc[test_idx, numeric + categorical]
    y_train = data.loc[train_idx, TARGET].to_numpy(dtype=float)
    y_test = data.loc[test_idx, TARGET].to_numpy(dtype=float)

    log("Обучение преобразования признаков…")
    preprocessor = make_preprocessor(numeric, categorical)
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    
    # Сохраняем препроцессор, чтобы модели можно было использовать позже
    prep_path = model_dir / "preprocessor.joblib"
    joblib.dump(preprocessor, prep_path)
    log(f"Препроцессор сохранен: {prep_path}")

    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        feature_names = np.array([f"feature_{i}" for i in range(X_train.shape[1])])

    rng = np.random.default_rng(RANDOM_STATE)
    n = min(sample_size, X_train.shape[0])
    sample_idx = rng.choice(X_train.shape[0], n, replace=False)
    X_sample, y_sample = X_train[sample_idx], y_train[sample_idx]
    X_search, X_valid, y_search, y_valid = train_test_split(X_sample, y_sample, test_size=0.25, random_state=RANDOM_STATE)

    selections = {}
    method_steps = [m for m in selected_methods]
    for step, method in enumerate(method_steps, start=1):
        log(f"Этап {step}/{len(method_steps)}: {method}…")
        if method == "Add-Del": selected = add_del(X_search, y_search, X_valid, y_valid, log)
        elif method == "Genetic": selected = genetic_algorithm(X_search, y_search, X_valid, y_valid, log=log)
        else: selected = ridge_selection(X_search, y_search)

        if not selected:
            log(f"Предупреждение: {method} не выбрал признаки.")
            continue
            
        selected = list(dict.fromkeys(i for i in selected if 0 <= i < X_train.shape[1]))
        if not selected: continue
        
        selections[method] = selected
        log(f"{method} завершён: {len(selected)} признаков")
        progress(step, len(method_steps) + 1)

    results = []
    predictions = {}
    selected_names = {}

    for method, selected in selections.items():
        selected_names[method] = [str(feature_names[i]) for i in selected]
        log(f"Обучение моделей для метода {method}…")
        Xtr, Xte = X_train[:, selected], X_test[:, selected]

        if "LinearRegression" in selected_models:
            linear = LinearRegression()
            linear.fit(Xtr, y_train)
            pred = linear.predict(Xte)
            
            # Сохранение модели
            model_path = model_dir / f"{method.replace(' ', '_')}_LinearRegression.joblib"
            joblib.dump(linear, model_path)
            log(f"Модель сохранена: {model_path.name}")

            results.append({
                "Метод отбора": method, "Регрессионная модель": "LinearRegression",
                "Количество признаков": len(selected),
                "MAE": mean_absolute_error(y_test, pred),
                "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
                "R2": r2_score(y_test, pred),
            })
            predictions[f"{method} + LinearRegression"] = pred

        if "Ridge" in selected_models:
            alpha = tune_ridge_alpha(X_train, y_train, selected, tune_sample_size)
            ridge = Ridge(alpha=alpha)
            ridge.fit(Xtr, y_train)
            pred = ridge.predict(Xte)
            
            # Сохранение модели
            model_path = model_dir / f"{method.replace(' ', '_')}_Ridge.joblib"
            joblib.dump(ridge, model_path)
            log(f"Модель сохранена: {model_path.name}")

            results.append({
                "Метод отбора": method, "Регрессионная модель": f"Ridge (alpha={alpha:g})",
                "Количество признаков": len(selected),
                "MAE": mean_absolute_error(y_test, pred),
                "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
                "R2": r2_score(y_test, pred),
            })
            predictions[f"{method} + Ridge"] = pred

    progress(len(method_steps) + 1, len(method_steps) + 1)
    frame = pd.DataFrame(results)
    if not frame.empty:
        frame = frame.sort_values("R2", ascending=False).reset_index(drop=True)
    if frame.empty:
        raise RuntimeError("Не удалось обучить ни одной модели.")

    log("Обучение и сохранение моделей завершено.")
    return {
        "results": frame, "predictions": predictions, "y_test": y_test,
        "selected_features": selected_names,
        "best_key": str(frame.iloc[0]["Метод отбора"]) + " + " + ("Ridge" if str(frame.iloc[0]["Регрессионная модель"]).startswith("Ridge") else "LinearRegression"),
    }