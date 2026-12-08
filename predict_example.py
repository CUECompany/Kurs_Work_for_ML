import joblib
import pandas as pd
from pathlib import Path

# Загружаем препроцессор и модель
model_dir = Path("saved_models")
preprocessor = joblib.load(model_dir / "preprocessor.joblib")
model = joblib.load(model_dir / "Add-Del_LinearRegression.joblib")  # или другую модель

# Пример данных для предсказания (замените на свои)
new_data = pd.DataFrame({
    "age": [30, 45],
    "bmi": [25.5, 30.2],
    "children": [1, 2],
    "sex": ["male", "female"],
    "smoker": ["no", "yes"],
    "region": ["northeast", "southwest"]
    # добавьте все необходимые признаки
})

# Преобразуем данные
X_new = preprocessor.transform(new_data)

# Делаем предсказание
predictions = model.predict(X_new)

print("Предсказанные медицинские расходы:")
for i, pred in enumerate(predictions):
    print(f"Пациент {i+1}: ${pred:,.2f}")