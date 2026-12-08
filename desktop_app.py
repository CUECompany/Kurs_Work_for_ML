import sys
import traceback
from datetime import datetime
from pathlib import Path
import pandas as pd
from PySide6.QtCore import QObject, QThread, Signal, Slot, Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QLineEdit, QMainWindow, QMessageBox, QProgressBar, QPushButton,
    QSpinBox, QTabWidget, QTableWidget, QTableWidgetItem,
    QTextEdit, QVBoxLayout, QWidget, QHeaderView
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from ml_service import MLService


class Worker(QObject):
    log = Signal(str)
    progress = Signal(int)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, csv_path, sample_size, tune_sample_size,
                 selected_methods, selected_models, output_dir):
        super().__init__()
        self.csv_path = csv_path
        self.sample_size = sample_size
        self.tune_sample_size = tune_sample_size
        self.selected_methods = selected_methods
        self.selected_models = selected_models
        self.output_dir = Path(output_dir)

    @Slot()
    def run(self):
        try:
            service = MLService(
                model_dir=self.output_dir / "models",
                plot_dir=self.output_dir,
            )
            result = service.analyze(
                self.csv_path,
                sample_size=self.sample_size,
                tune_sample_size=self.tune_sample_size,
                selected_methods=self.selected_methods,
                selected_models=self.selected_models,
                log_callback=lambda msg: self.log.emit(str(msg)),
                progress_callback=lambda current, total: self.progress.emit(
                    int(current / total * 100)
                ),
            )
            # Сохраняем полный комплект результатов в отдельной папке запуска.
            self.output_dir.mkdir(parents=True, exist_ok=True)
            result["results"].to_csv(
                self.output_dir / "model_comparison_results.csv",
                index=False, encoding="utf-8-sig"
            )
            feature_lines = []
            for method, names in result["selected_features"].items():
                feature_lines.append(f"{method} — {len(names)} признаков")
                feature_lines.extend(f"- {name}" for name in names)
                feature_lines.append("")
            (self.output_dir / "selected_features.txt").write_text(
                "\n".join(feature_lines), encoding="utf-8"
            )
            import pandas as pd
            prediction_frame = pd.DataFrame({"y_true": result["y_test"]})
            for key, values in result["predictions"].items():
                safe_key = key.replace("/", "_")
                prediction_frame[safe_key] = values
            prediction_frame.to_csv(
                self.output_dir / "test_predictions.csv",
                index=False, encoding="utf-8-sig"
            )
            best = result["results"].iloc[0]
            summary = (
                f"Лучшая комбинация: {best['Метод отбора']} + {best['Регрессионная модель']}\n"
                f"MAE: {best['MAE']:.6f}\nRMSE: {best['RMSE']:.6f}\nR2: {best['R2']:.6f}\n"
                f"Графики и модели сохранены в: {self.output_dir.resolve()}\n"
            )
            (self.output_dir / "summary.txt").write_text(summary, encoding="utf-8")
            self.finished.emit(result)
        except Exception:
            self.failed.emit(traceback.format_exc())


class MetricCard(QFrame):
    def __init__(self, title, value="—"):
        super().__init__()
        self.setObjectName("metricCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(6)

        self.title = QLabel(title.upper())
        self.title.setObjectName("metricTitle")
        self.title.setWordWrap(True)
        self.value = QLabel(value)
        self.value.setObjectName("metricValue")
        self.value.setWordWrap(True)

        layout.addWidget(self.title)
        layout.addWidget(self.value)

    def set_value(self, value):
        self.value.setText(str(value))


class PlotCanvas(FigureCanvas):
    def __init__(self):
        self.figure = Figure(figsize=(10, 5), tight_layout=True, facecolor='#F8FAFC')
        self.ax = self.figure.add_subplot(111)
        super().__init__(self.figure)

    def draw_bar(self, frame):
        self.ax.clear()
        self.ax.set_facecolor('#F8FAFC')
        labels = [
            f"{row['Метод отбора']}\n{row['Регрессионная модель']}"
            for _, row in frame.iterrows()
        ]
        bars = self.ax.bar(labels, frame["R2"].astype(float), color='#3B82F6', width=0.6)
        self.ax.bar_label(bars, padding=4, fontsize=10, color='#1E293B',
                          fmt=lambda x: f"{x:.3f}")
        self.ax.set_ylabel("R²", fontsize=12, color='#475569')
        self.ax.set_title("Сравнение моделей на тестовой выборке",
                          fontsize=15, fontweight='bold', color='#0F172A', pad=15)
        self.ax.tick_params(axis='x', labelrotation=15, colors='#64748B', labelsize=10)
        self.ax.tick_params(axis='y', colors='#64748B', labelsize=10)
        for spine in ('top', 'right'):
            self.ax.spines[spine].set_visible(False)
        self.ax.spines['left'].set_color('#E2E8F0')
        self.ax.spines['bottom'].set_color('#E2E8F0')
        self.figure.tight_layout()
        self.draw()

    def draw_scatter(self, y_test, y_pred, title):
        self.ax.clear()
        self.ax.set_facecolor('#F8FAFC')
        self.ax.scatter(y_test, y_pred, alpha=0.25, s=16, color='#2563EB', edgecolors='none')
        low = min(y_test.min(), y_pred.min())
        high = max(y_test.max(), y_pred.max())
        self.ax.plot([low, high], [low, high], '--', color='#EF4444', linewidth=1.5,
                     label='Идеальное предсказание')
        self.ax.set_xlabel("Фактические расходы", fontsize=12, color='#475569')
        self.ax.set_ylabel("Предсказанные расходы", fontsize=12, color='#475569')
        self.ax.set_title(title, fontsize=14, fontweight='bold', color='#0F172A', pad=15)
        self.ax.legend(loc='upper left', fontsize=11, frameon=False)
        self.ax.tick_params(colors='#64748B', labelsize=10)
        for spine in ('top', 'right'):
            self.ax.spines[spine].set_visible(False)
        self.ax.spines['left'].set_color('#E2E8F0')
        self.ax.spines['bottom'].set_color('#E2E8F0')
        self.figure.tight_layout()
        self.draw()


class CheckboxPanel(QFrame):
    """Группа отдельных карточек выбора алгоритмов или моделей."""
    def __init__(self, title, accent_color="#2563EB", columns=3):
        super().__init__()
        self.setObjectName("checkboxPanel")
        self.columns = columns
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 14)
        outer.setSpacing(10)

        header = QLabel(title)
        header.setObjectName("panelHeader")
        header.setStyleSheet(
            f"color: {accent_color}; font-weight: 750; font-size: 13px;"
        )
        outer.addWidget(header)

        self.cards_grid = QGridLayout()
        self.cards_grid.setHorizontalSpacing(10)
        self.cards_grid.setVerticalSpacing(10)
        outer.addLayout(self.cards_grid)

    def add_checkbox(self, text, checked=True, description=""):
        card = QFrame()
        card.setObjectName("optionCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 10, 12, 10)
        card_layout.setSpacing(6)

        cb = QCheckBox(text)
        cb.setObjectName("optionCheck")
        cb.setChecked(checked)
        cb.setMinimumHeight(26)
        card_layout.addWidget(cb)

        detail = QLabel(description)
        detail.setObjectName("optionDescription")
        detail.setWordWrap(True)
        card_layout.addWidget(detail)

        index = self.cards_grid.count()
        self.cards_grid.addWidget(card, index // self.columns, index % self.columns)
        return cb


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Анализ медицинских расходов — ML Desktop")
        self.setMinimumSize(1150, 800)
        self.worker_thread = None
        self.worker = None
        self.result = None
        self.project_dir = Path(__file__).resolve().parent
        self.dataset_path = self.project_dir / "medical_insurance_700k (1).csv"
        self._build_ui()
        self._apply_style()

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(20, 16, 20, 16)
        outer.setSpacing(12)

        # Header
        header = QHBoxLayout()
        title_block = QVBoxLayout()
        title_block.setSpacing(4)
        title = QLabel("Моделирование медицинских расходов")
        title.setObjectName("mainTitle")
        subtitle = QLabel(
            "LinearRegression и Ridge · Add-Del, генетический алгоритм и Ridge L2"
        )
        subtitle.setObjectName("subtitle")
        title_block.addWidget(title)
        title_block.addWidget(subtitle)
        header.addLayout(title_block, 1)
        self.status_label = QLabel("Ожидание файла")
        self.status_label.setObjectName("status")
        header.addWidget(self.status_label)
        outer.addLayout(header)

        # ================= ВЕРХНИЕ ВКЛАДКИ =================
        self.top_tabs = QTabWidget()
        self.top_tabs.setObjectName("topTabs")

        # ---------- Вкладка "Настройки и запуск" ----------
        settings_tab = QWidget()
        settings_outer = QVBoxLayout(settings_tab)
        settings_outer.setContentsMargins(16, 16, 16, 16)
        settings_outer.setSpacing(16)

        settings_panel = QFrame()
        settings_panel.setObjectName("panel")
        settings_layout = QVBoxLayout(settings_panel)
        settings_layout.setContentsMargins(20, 18, 20, 18)
        settings_layout.setSpacing(14)

        grid = QGridLayout()
        grid.setHorizontalSpacing(20)
        grid.setVerticalSpacing(12)

        # CSV path
        lbl_path = QLabel("CSV-файл с данными:")
        lbl_path.setMinimumWidth(220)
        grid.addWidget(lbl_path, 0, 0)
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("Выберите medical_insurance_700k.csv…")
        self.path_edit.setReadOnly(True)
        self.path_edit.setMinimumHeight(32)
        grid.addWidget(self.path_edit, 0, 1)
        self.browse_btn = QPushButton("Встроенный датасет")
        self.browse_btn.setMinimumHeight(32)
        grid.addWidget(self.browse_btn, 0, 2)
        if self.dataset_path.is_file():
            self.path_edit.setText(str(self.dataset_path))
        else:
            self.path_edit.setText("Файл medical_insurance_700k (1).csv не найден")

        # Sample size
        grid.addWidget(QLabel("Размер выборки для отбора:"), 1, 0)
        self.sample_spin = QSpinBox()
        self.sample_spin.setRange(1000, 200000)
        self.sample_spin.setSingleStep(1000)
        self.sample_spin.setValue(12000)
        self.sample_spin.setGroupSeparatorShown(True)
        self.sample_spin.setMinimumHeight(32)
        grid.addWidget(self.sample_spin, 1, 1, 1, 2)

        # Tune size
        grid.addWidget(QLabel("Выборка для подбора Ridge alpha:"), 2, 0)
        self.tune_spin = QSpinBox()
        self.tune_spin.setRange(5000, 200000)
        self.tune_spin.setSingleStep(5000)
        self.tune_spin.setValue(60000)
        self.tune_spin.setGroupSeparatorShown(True)
        self.tune_spin.setMinimumHeight(32)
        grid.addWidget(self.tune_spin, 2, 1, 1, 2)

        # Отдельные вкладки для алгоритмов отбора и регрессионных моделей.
        selection_tabs = QTabWidget()
        selection_tabs.setObjectName("selectionTabs")

        methods_tab = QWidget()
        methods_layout = QVBoxLayout(methods_tab)
        methods_layout.setContentsMargins(6, 8, 6, 8)
        methods_panel = CheckboxPanel("Алгоритмы отбора признаков", "#2563EB", columns=3)
        self.method_add_del = methods_panel.add_checkbox(
            "Add-Del", True,
            "Последовательное добавление и удаление признаков по качеству модели.")
        self.method_genetic = methods_panel.add_checkbox(
            "Генетический алгоритм", True,
            "Эволюционный поиск подмножества признаков с помощью отбора, скрещивания и мутаций.")
        self.method_ridge = methods_panel.add_checkbox(
            "Ridge L2", True,
            "Встроенный отбор по величине коэффициентов регуляризованной модели Ridge.")
        methods_layout.addWidget(methods_panel)
        methods_layout.addStretch()
        selection_tabs.addTab(methods_tab, "1. Алгоритмы отбора")

        models_tab = QWidget()
        models_layout = QVBoxLayout(models_tab)
        models_layout.setContentsMargins(6, 8, 6, 8)
        models_panel = CheckboxPanel("Регрессионные модели", "#059669", columns=2)
        self.model_linear = models_panel.add_checkbox(
            "LinearRegression", True,
            "Линейная регрессия без L2-регуляризации; базовая модель для сравнения.")
        self.model_ridge = models_panel.add_checkbox(
            "Ridge", True,
            "Линейная регрессия с L2-регуляризацией и подбором параметра alpha.")
        models_layout.addWidget(models_panel)
        models_layout.addStretch()
        selection_tabs.addTab(models_tab, "2. Модели регрессии")
        grid.addWidget(selection_tabs, 3, 0, 2, 3)

        # Actions
        actions = QHBoxLayout()
        actions.setSpacing(12)
        self.run_btn = QPushButton("▶  Запустить обучение")
        self.run_btn.setObjectName("primaryButton")
        self.run_btn.setMinimumHeight(40)
        self.run_btn.clicked.connect(self.start_analysis)
        self.save_btn = QPushButton("Сохранить таблицу результатов")
        self.save_btn.setMinimumHeight(40)
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self.save_results)
        actions.addWidget(self.run_btn)
        actions.addWidget(self.save_btn)
        actions.addStretch()
        grid.addLayout(actions, 5, 0, 1, 3)

        settings_layout.addLayout(grid)
        settings_outer.addWidget(settings_panel)
        settings_outer.addStretch()

        self.top_tabs.addTab(settings_tab, "⚙  Настройки и запуск")

        # ---------- Вкладка "Результаты" ----------
        results_tab = QWidget()
        results_outer = QVBoxLayout(results_tab)
        results_outer.setContentsMargins(16, 16, 16, 16)
        results_outer.setSpacing(14)

        # Metric cards
        cards = QHBoxLayout()
        cards.setSpacing(14)
        self.card_r2 = MetricCard("Лучший R²")
        self.card_mae = MetricCard("MAE")
        self.card_rmse = MetricCard("RMSE")
        self.card_model = MetricCard("Лучшая комбинация")
        cards.addWidget(self.card_r2)
        cards.addWidget(self.card_mae)
        cards.addWidget(self.card_rmse)
        cards.addWidget(self.card_model, 1)
        results_outer.addLayout(cards)

        # Inner tabs (graphs / table / features / log)
        self.inner_tabs = QTabWidget()
        self.inner_tabs.setObjectName("mainTabs")

        # Table
        table_tab = QWidget()
        table_layout = QVBoxLayout(table_tab)
        table_layout.setContentsMargins(8, 8, 8, 8)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels([
            "Метод отбора", "Регрессионная модель", "Признаков", "MAE", "RMSE", "R²"
        ])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        table_layout.addWidget(self.table)
        self.inner_tabs.addTab(table_tab, "📊  Таблица")

        # Bar chart
        bar_tab = QWidget()
        bar_layout = QVBoxLayout(bar_tab)
        bar_layout.setContentsMargins(8, 8, 8, 8)
        self.bar_canvas = PlotCanvas()
        bar_layout.addWidget(self.bar_canvas)
        self.inner_tabs.addTab(bar_tab, "📈  Сравнение R²")

        # Scatter
        scatter_tab = QWidget()
        scatter_layout = QVBoxLayout(scatter_tab)
        scatter_layout.setContentsMargins(8, 8, 8, 8)
        self.scatter_canvas = PlotCanvas()
        scatter_layout.addWidget(self.scatter_canvas)
        self.inner_tabs.addTab(scatter_tab, "🎯  Факт vs Предсказание")

        # Features
        features_tab = QWidget()
        features_layout = QVBoxLayout(features_tab)
        features_layout.setContentsMargins(8, 8, 8, 8)
        self.features_text = QTextEdit()
        self.features_text.setReadOnly(True)
        features_layout.addWidget(self.features_text)
        self.inner_tabs.addTab(features_tab, "🔍  Выбранные признаки")

        # Log
        log_tab = QWidget()
        log_layout = QVBoxLayout(log_tab)
        log_layout.setContentsMargins(8, 8, 8, 8)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setPlaceholderText(
            "Здесь будет отображаться ход загрузки данных, отбора признаков и обучения моделей.")
        log_layout.addWidget(self.log_text)
        self.inner_tabs.addTab(log_tab, "🧾  Журнал")

        results_outer.addWidget(self.inner_tabs, 1)

        self.top_tabs.addTab(results_tab, "📊  Результаты")

        outer.addWidget(self.top_tabs, 1)

        # Progress bar
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFormat("Готовность: %p%")
        self.progress.setMinimumHeight(22)
        outer.addWidget(self.progress)

    def _apply_style(self):
        # Встроенная SVG-картинка (base64) — синий квадрат с белой галочкой
        # Это надежный способ отрисовки в Qt, не зависящий от внешних файлов.
        checked_svg = (
            "data:image/svg+xml;base64,"
            "PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIxOCIgaGVpZ2h0PSIxOCIgdmlld0JveD0iMCAwIDE4IDE4Ij4KPHBhdGggZD0iTTQgOSBMNy41IDEyLjUgTDE0IDUiIGZpbGw9Im5vbmUiIHN0cm9rZT0id2hpdGUiIHN0cm9rZS13aWR0aD0iMi41IiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiLz4KPC9zdmc+"
        )

        self.setStyleSheet(f"""
            QMainWindow, QWidget {{
                background: #F8FAFC;
                color: #0F172A;
                font-family: 'Segoe UI', 'Roboto', sans-serif;
                font-size: 13px;
            }}
            QLabel#mainTitle {{ font-size: 24px; font-weight: 700; color: #1E293B; }}
            QLabel#subtitle {{ color: #64748B; font-size: 12px; }}

            QLabel#status {{
                background: #E0F2FE; color: #0369A1;
                padding: 8px 16px; border-radius: 16px;
                font-weight: 600; font-size: 12px;
            }}

            QFrame#panel {{
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 12px;
            }}

            QFrame#checkboxPanel {{
                background: #F8FAFC;
                border: 1px solid #E2E8F0;
                border-radius: 14px;
            }}
            QFrame#optionCard {{
                background: #FFFFFF;
                border: 1px solid #DCE5F0;
                border-radius: 11px;
            }}
            QFrame#optionCard:hover {{
                border: 1px solid #93B4E8;
                background: #FBFDFF;
            }}
            QLabel#optionDescription {{
                color: #64748B;
                font-size: 11px;
                line-height: 1.25;
            }}
            QLabel#panelHeader {{
                font-size: 13px;
                font-weight: 750;
            }}

            /* === ЧЕКБОКС === */
            QCheckBox#optionCheck {{
                color: #172554;
                font-size: 13px;
                font-weight: 700;
                spacing: 9px;
                padding: 2px;
                background: transparent;
            }}
            
            /* Невыделенное состояние — белый фон, серая рамка */
            QCheckBox#optionCheck::indicator {{
                width: 18px;
                height: 18px;
                border-radius: 4px;
                border: 2px solid #94A3B8;
                background: #FFFFFF;
            }}
            QCheckBox#optionCheck::indicator:hover {{
                border-color: #3B82F6;
            }}
            
            /* Выделенное состояние — синий фон, белая галочка */
            QCheckBox#optionCheck::indicator:checked {{
                background: #2563EB;        /* Синий фон */
                border-color: #2563EB;      /* Синяя рамка */
                image: url("{checked_svg}"); /* Белая галочка */
            }}
            QCheckBox#optionCheck::indicator:checked:hover {{
                background: #1D4ED8;
                border-color: #1D4ED8;
            }}

            QFrame#metricCard {{
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 10px;
            }}
            QLabel#metricTitle {{ color: #64748B; font-size: 11px; font-weight: 700; }}
            QLabel#metricValue {{ color: #0F172A; font-size: 22px; font-weight: 700; }}

            QLineEdit {{
                background: #FFFFFF;
                border: 1px solid #CBD5E1;
                border-radius: 6px;
                padding: 6px 10px;
                selection-background-color: #DBEAFE;
                color: #1E293B;
            }}
            QLineEdit:focus {{ border: 1px solid #3B82F6; }}

            QSpinBox {{
                background: #FFFFFF;
                border: 1px solid #CBD5E1;
                border-radius: 6px;
                padding: 4px 8px;
                color: #1E293B;
            }}
            QSpinBox:focus {{ border: 1px solid #3B82F6; }}

            QTextEdit {{
                background: #FFFFFF;
                border: 1px solid #CBD5E1;
                border-radius: 6px;
                padding: 8px;
                color: #1E293B;
            }}

            QPushButton {{
                background: #FFFFFF;
                border: 1px solid #CBD5E1;
                border-radius: 8px;
                padding: 8px 16px;
                font-weight: 600;
                color: #334155;
                font-size: 13px;
            }}
            QPushButton:hover {{ background: #F1F5F9; border-color: #94A3B8; }}
            QPushButton:pressed {{ background: #E2E8F0; }}
            QPushButton:disabled {{ background: #F8FAFC; color: #94A3B8; border-color: #E2E8F0; }}

            QPushButton#primaryButton {{
                background: #2563EB;
                color: #FFFFFF;
                border: none;
                padding: 10px 22px;
                font-size: 13px;
                font-weight: 700;
            }}
            QPushButton#primaryButton:hover {{ background: #1D4ED8; }}
            QPushButton#primaryButton:pressed {{ background: #1E40AF; }}
            QPushButton#primaryButton:disabled {{ background: #93C5FD; }}

            QTableWidget {{
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 6px;
                gridline-color: #F1F5F9;
                font-size: 13px;
            }}
            QTableWidget::item {{ padding: 8px; }}
            QTableWidget::item:selected {{ background: #EFF6FF; color: #1E3A8A; }}
            QHeaderView::section {{
                background: #F8FAFC;
                color: #475569;
                padding: 10px;
                border: none;
                border-bottom: 2px solid #E2E8F0;
                font-weight: 700;
                font-size: 12px;
            }}

            QTabWidget#topTabs::pane {{
                border: 1px solid #E2E8F0;
                border-radius: 10px;
                background: #FFFFFF;
            }}
            QTabWidget#topTabs > QTabBar::tab {{
                background: transparent;
                color: #64748B;
                padding: 12px 26px;
                border: none;
                border-bottom: 3px solid transparent;
                font-weight: 700;
                font-size: 14px;
                margin-right: 4px;
            }}
            QTabWidget#topTabs > QTabBar::tab:selected {{
                color: #2563EB;
                border-bottom: 3px solid #2563EB;
            }}
            QTabWidget#topTabs > QTabBar::tab:hover {{ color: #1E293B; }}

            QTabWidget#mainTabs::pane {{
                border: 1px solid #E2E8F0;
                border-radius: 8px;
                background: #FFFFFF;
            }}
            QTabWidget#mainTabs > QTabBar::tab {{
                background: transparent;
                color: #64748B;
                padding: 10px 20px;
                border: none;
                border-bottom: 3px solid transparent;
                font-weight: 600;
                font-size: 13px;
                margin-right: 4px;
            }}
            QTabWidget#mainTabs > QTabBar::tab:selected {{
                color: #2563EB;
                border-bottom: 3px solid #2563EB;
            }}
            QTabWidget#mainTabs > QTabBar::tab:hover {{ color: #1E293B; }}

            QProgressBar {{
                background: #E2E8F0;
                border: none;
                border-radius: 10px;
                text-align: center;
                color: #475569;
                font-weight: 600;
                font-size: 11px;
            }}
            QProgressBar::chunk {{
                background: #2563EB;
                border-radius: 10px;
            }}
        """)

    def choose_file(self):
        """Загрузка пользовательских CSV отключена: используется датасет проекта."""
        return

    def start_analysis(self):
        csv_path = str(self.dataset_path)
        if not self.dataset_path.is_file():
            QMessageBox.critical(
                self, "Не найден датасет",
                "Поместите medical_insurance_700k (1).csv рядом с desktop_app.py."
            )
            return

        selected_methods = []
        if self.method_add_del.isChecked():
            selected_methods.append("Add-Del")
        if self.method_genetic.isChecked():
            selected_methods.append("Genetic")
        if self.method_ridge.isChecked():
            selected_methods.append("Ridge L2")

        selected_models = []
        if self.model_linear.isChecked():
            selected_models.append("LinearRegression")
        if self.model_ridge.isChecked():
            selected_models.append("Ridge")

        if not selected_methods:
            QMessageBox.warning(self, "Не выбран алгоритм",
                                "Выберите хотя бы один алгоритм отбора признаков.")
            return
        if not selected_models:
            QMessageBox.warning(self, "Не выбрана модель",
                                "Выберите хотя бы одну регрессионную модель.")
            return

        self.run_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.status_label.setText("Выполняется обучение…")
        self.status_label.setStyleSheet("background: #FEF3C7; color: #92400E;")
        self.progress.setValue(0)
        self.table.setRowCount(0)
        self.features_text.clear()
        self.log_text.clear()
        self.result = None
        for card in (self.card_r2, self.card_mae, self.card_rmse, self.card_model):
            card.set_value("—")

        # Пока идёт обучение — показываем вкладку "Результаты" (там журнал)
        self.top_tabs.setCurrentIndex(1)
        self.inner_tabs.setCurrentWidget(self.log_text.parentWidget())

        self.worker_thread = QThread(self)
        run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_dir = self.project_dir / "result" / f"run_{run_stamp}"
        self.worker = Worker(
            csv_path, self.sample_spin.value(), self.tune_spin.value(),
            selected_methods, selected_models, output_dir
        )
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.progress.setValue)
        self.worker.log.connect(self.log_text.append)
        self.worker.finished.connect(self.analysis_finished)
        self.worker.failed.connect(self.analysis_failed)
        self.worker.finished.connect(self.worker_thread.quit)
        self.worker.failed.connect(self.worker_thread.quit)
        self.worker_thread.finished.connect(self.worker.deleteLater)
        self.worker_thread.finished.connect(self.worker_thread.deleteLater)
        self.worker_thread.start()

    @Slot(object)
    def analysis_finished(self, result):
        self.result = result
        frame = result["results"]

        self.table.setRowCount(len(frame))
        for row_idx, (_, row) in enumerate(frame.iterrows()):
            values = [
                row["Метод отбора"],
                row["Регрессионная модель"],
                int(row["Количество признаков"]),
                f"{row['MAE']:,.3f}",
                f"{row['RMSE']:,.3f}",
                f"{row['R2']:.5f}",
            ]
            for col_idx, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if col_idx >= 2:
                    item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(row_idx, col_idx, item)

        best = frame.iloc[0]
        self.card_r2.set_value(f"{best['R2']:.5f}")
        self.card_mae.set_value(f"{best['MAE']:,.2f}")
        self.card_rmse.set_value(f"{best['RMSE']:,.2f}")
        self.card_model.set_value(f"{best['Метод отбора']} · {best['Регрессионная модель']}")

        self.bar_canvas.draw_bar(frame)

        best_key = result["best_key"]
        y_test = result["y_test"]
        y_pred = result["predictions"][best_key]
        scatter_title = f"Лучшая модель: {best_key}"
        self.scatter_canvas.draw_scatter(y_test, y_pred, scatter_title)

        blocks = []
        for method, names in result["selected_features"].items():
            blocks.append(f"<b>{method}</b> — {len(names)} признаков")
            blocks.extend(f"  • {name}" for name in names)
            blocks.append("")
        self.features_text.setHtml("<br>".join(blocks))

        self.progress.setValue(100)
        self.status_label.setText("Готово")
        self.status_label.setStyleSheet("background: #DCFCE7; color: #166534;")
        self.run_btn.setEnabled(True)
        self.save_btn.setEnabled(True)
        self.log_text.append(
            f"\nВсе файлы этого запуска сохранены в: "
            f"{(self.project_dir / 'result').resolve()}"
        )

        # Переключаемся на вкладку "Результаты" → "Таблица"
        self.top_tabs.setCurrentIndex(1)
        self.inner_tabs.setCurrentIndex(0)

    @Slot(str)
    def analysis_failed(self, error_text):
        self.status_label.setText("Ошибка")
        self.status_label.setStyleSheet("background: #FEE2E2; color: #991B1B;")
        self.run_btn.setEnabled(True)
        self.save_btn.setEnabled(False)
        QMessageBox.critical(
            self, "Ошибка выполнения",
            f"Во время анализа возникла ошибка:\n\n{error_text}"
        )

    def save_results(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить дополнительную копию результатов",
            str(self.project_dir / "result" / "model_comparison_results.csv"),
            "CSV-файлы (*.csv)"
        )
        if path:
            self.result["results"].to_csv(path, index=False, encoding="utf-8-sig")
            QMessageBox.information(self, "Сохранено", f"Результаты сохранены:\n{path}")

    def closeEvent(self, event):
        if self.worker_thread is not None and self.worker_thread.isRunning():
            QMessageBox.warning(
                self, "Обучение выполняется",
                "Дождитесь завершения обучения перед закрытием приложения."
            )
            event.ignore()
        else:
            event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("ML Medical Cost Desktop")
    app.setFont(QFont("Segoe UI", 10))
    window = MainWindow()
    window.showMaximized()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
