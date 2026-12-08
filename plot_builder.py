"""Построение PNG-графиков для десктопного приложения и Telegram-бота."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


class PlotBuilder:
    """Создаёт изображения по результатам обучения моделей."""

    def __init__(self, output_dir="results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def build_comparison(self, result):
        frame = result["results"]
        labels = [
            f"{row['Метод отбора']}\n{row['Регрессионная модель']}"
            for _, row in frame.iterrows()
        ]
        path = self.output_dir / "model_comparison.png"
        fig, ax = plt.subplots(figsize=(11, 6))
        bars = ax.bar(labels, frame["R2"].astype(float))
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.set_title("Сравнение моделей по коэффициенту R²")
        ax.set_ylabel("R²")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
        return path

    def build_prediction(self, result):
        best_key = result["best_key"]
        y_test = result["y_test"]
        y_pred = result["predictions"][best_key]
        path = self.output_dir / "best_model_prediction.png"
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.scatter(y_test, y_pred, alpha=0.25, s=14)
        low = min(float(y_test.min()), float(y_pred.min()))
        high = max(float(y_test.max()), float(y_pred.max()))
        ax.plot([low, high], [low, high], "--", label="Идеальное предсказание")
        ax.set_xlabel("Фактические расходы")
        ax.set_ylabel("Предсказанные расходы")
        ax.set_title(f"Факт и прогноз: {best_key}")
        ax.legend()
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
        return path

    def build_all(self, result):
        return [self.build_comparison(result), self.build_prediction(result)]
