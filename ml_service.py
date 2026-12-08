"""Общий объектный сервис анализа для разных пользовательских интерфейсов."""
from pathlib import Path

from ml_core import run_analysis
from plot_builder import PlotBuilder


class MLService:
    """Единая точка запуска ML-конвейера с настраиваемыми каталогами вывода."""

    def __init__(self, model_dir=None, plot_dir="result"):
        self.plot_dir = Path(plot_dir)
        self.model_dir = Path(model_dir) if model_dir else self.plot_dir / "models"
        self.plot_builder = PlotBuilder(self.plot_dir)

    def analyze(self, csv_path, sample_size=12000, tune_sample_size=60000,
                selected_methods=None, selected_models=None,
                log_callback=None, progress_callback=None):
        """Запускает ML-конвейер, сохраняет модели и PNG-графики."""
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.plot_dir.mkdir(parents=True, exist_ok=True)
        result = run_analysis(
            csv_path,
            sample_size=sample_size,
            tune_sample_size=tune_sample_size,
            selected_methods=selected_methods,
            selected_models=selected_models,
            log=log_callback or (lambda message: None),
            progress=progress_callback or (lambda current, total: None),
            model_dir=self.model_dir,
        )
        result["plot_paths"] = self.plot_builder.build_all(result)
        return result
