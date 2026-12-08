"""Telegram-интерфейс к общему сервису машинного обучения."""
import os
import threading
import traceback
from pathlib import Path

import telebot
from telebot import types

from ml_service import MLService


class UserSettings:
    """Настройки отдельного пользователя Telegram."""
    def __init__(self, dataset_path):
        self.sample_size = 12000
        self.tune_sample_size = 60000
        self.methods = ["Add-Del", "Genetic", "Ridge L2"]
        self.models = ["LinearRegression", "Ridge"]
        self.waiting_for = None


class TelegramBot:
    """Бот для настройки, запуска анализа и отправки результатов."""
    METHODS = ["Add-Del", "Genetic", "Ridge L2"]
    MODELS = ["LinearRegression", "Ridge"]

    def __init__(self, token, dataset_path):
        self.bot = telebot.TeleBot(token)
        self.dataset_path = Path(dataset_path)
        self.users = {}
        self._register_handlers()

    def _settings(self, user_id):
        if user_id not in self.users:
            self.users[user_id] = UserSettings(self.dataset_path)
        return self.users[user_id]

    def _main_keyboard(self):
        keyboard = types.InlineKeyboardMarkup(row_width=2)
        keyboard.add(
            types.InlineKeyboardButton("Алгоритмы отбора", callback_data="methods"),
            types.InlineKeyboardButton("Модели", callback_data="models"),
            types.InlineKeyboardButton("Размер выборки", callback_data="sample"),
            types.InlineKeyboardButton("Выборка Ridge alpha", callback_data="tune"),
            types.InlineKeyboardButton("Запустить анализ", callback_data="run"),
        )
        return keyboard

    def _selection_keyboard(self, user, kind):
        keyboard = types.InlineKeyboardMarkup(row_width=1)
        values = self.METHODS if kind == "methods" else self.MODELS
        selected = user.methods if kind == "methods" else user.models
        for value in values:
            mark = "☑" if value in selected else "☐"
            keyboard.add(types.InlineKeyboardButton(
                f"{mark} {value}", callback_data=f"toggle:{kind}:{value}"
            ))
        keyboard.add(types.InlineKeyboardButton("Готово", callback_data="menu"))
        return keyboard

    def _register_handlers(self):
        @self.bot.message_handler(commands=["start", "menu"])
        def start(message):
            user = self._settings(message.from_user.id)
            self.bot.send_message(
                message.chat.id,
                "ML Medical Cost\n\nНастрой параметры анализа. "
                "По умолчанию используется встроенный CSV-файл.",
                reply_markup=self._main_keyboard(),
            )

        @self.bot.message_handler(content_types=["document"])
        def reject_document(message):
            self.bot.reply_to(
                message,
                "Загрузка CSV отключена. Бот всегда использует встроенный "
                "medical_insurance_700k (1).csv из папки проекта.",
                reply_markup=self._main_keyboard(),
            )

        @self.bot.message_handler(func=lambda message: self._settings(message.from_user.id).waiting_for is not None)
        def receive_setting(message):
            user = self._settings(message.from_user.id)
            setting = user.waiting_for
            user.waiting_for = None
            try:
                value = int(message.text.strip())
                if value < 1000 or value > 200000:
                    raise ValueError
                if setting == "sample":
                    user.sample_size = value
                else:
                    user.tune_sample_size = value
                self.bot.send_message(message.chat.id, "Настройка сохранена.", reply_markup=self._main_keyboard())
            except (ValueError, AttributeError):
                self.bot.send_message(message.chat.id, "Введи целое число от 1000 до 200000.")

        @self.bot.callback_query_handler(func=lambda call: True)
        def callbacks(call):
            user = self._settings(call.from_user.id)
            data = call.data
            self.bot.answer_callback_query(call.id)
            if data == "menu":
                self.bot.send_message(call.message.chat.id, "Настройки анализа:", reply_markup=self._main_keyboard())
            elif data in ("methods", "models"):
                self.bot.send_message(call.message.chat.id, "Выбери нужные варианты. Повторное нажатие снимает выбор.", reply_markup=self._selection_keyboard(user, data))
            elif data.startswith("toggle:"):
                _, kind, value = data.split(":", 2)
                selected = user.methods if kind == "methods" else user.models
                if value in selected:
                    selected.remove(value)
                else:
                    selected.append(value)
                self.bot.edit_message_reply_markup(call.message.chat.id, call.message.message_id, reply_markup=self._selection_keyboard(user, kind))
            elif data in ("sample", "tune"):
                user.waiting_for = data
                current = user.sample_size if data == "sample" else user.tune_sample_size
                self.bot.send_message(call.message.chat.id, f"Введи размер выборки (1000–200000). Сейчас: {current}")
            elif data == "run":
                if not user.methods or not user.models:
                    self.bot.send_message(call.message.chat.id, "Выбери хотя бы один алгоритм и одну модель.")
                    return
                if not self.dataset_path.is_file():
                    self.bot.send_message(
                        call.message.chat.id,
                        "Не найден medical_insurance_700k (1).csv рядом с telegram_bot.py."
                    )
                    return
                self.bot.send_message(call.message.chat.id, "Обучение запущено. Это может занять некоторое время.")
                thread = threading.Thread(
                    target=self._run_analysis,
                    args=(call.message.chat.id, user), daemon=True
                )
                thread.start()

    def _run_analysis(self, chat_id, user):
        try:
            service = MLService(plot_dir=f"results/{chat_id}")
            result = service.analyze(
                self.dataset_path,
                sample_size=user.sample_size,
                tune_sample_size=user.tune_sample_size,
                selected_methods=list(user.methods),
                selected_models=list(user.models),
                log_callback=lambda message: None,
            )
            self._send_results(chat_id, result)
        except Exception as error:
            self.bot.send_message(chat_id, f"Во время анализа произошла ошибка: {error}\n\nПодробности записаны в журнал приложения.")
            traceback.print_exc()

    def _send_results(self, chat_id, result):
        frame = result["results"]
        best = frame.iloc[0]
        lines = ["Результаты анализа:", ""]
        for _, row in frame.iterrows():
            lines.append(
                f"{row['Метод отбора']} + {row['Регрессионная модель']}\n"
                f"Признаков: {int(row['Количество признаков'])}; "
                f"MAE: {row['MAE']:,.3f}; RMSE: {row['RMSE']:,.3f}; R²: {row['R2']:.5f}"
            )
        lines.extend([
            "", f"Лучшая комбинация: {best['Метод отбора']} + {best['Регрессионная модель']}",
            f"Лучший R²: {best['R2']:.5f}", "", "Графики результатов:",
        ])
        self.bot.send_message(chat_id, "\n\n".join(lines))
        for image_path in result["plot_paths"]:
            with open(image_path, "rb") as image_file:
                self.bot.send_photo(chat_id, image_file, caption=Path(image_path).name)
        feature_lines = ["Выбранные признаки:"]
        for method, names in result["selected_features"].items():
            feature_lines.append(f"\n{method} ({len(names)}):")
            feature_lines.extend(f"• {name}" for name in names)
        text = "\n".join(feature_lines)
        for start in range(0, len(text), 3900):
            self.bot.send_message(chat_id, text[start:start + 3900])

    def run(self):
        print("Telegram-бот запущен. Для остановки нажмите Ctrl+C.")
        self.bot.infinity_polling(skip_pending=True, timeout=30, long_polling_timeout=30)


def main():
    token = "9201805291:AAGcap_Xdf5159aOJeLkR-6qx9ak6aEAmAU"
    if not token:
        raise RuntimeError("Не задан TELEGRAM_BOT_TOKEN. Создай переменную окружения с токеном от BotFather.")
    project_dir = Path(__file__).resolve().parent
    dataset = project_dir / "medical_insurance_700k (1).csv"
    if not dataset.exists():
        dataset = project_dir / "medical_insurance_700k.csv"
    TelegramBot(token, dataset).run()


if __name__ == "__main__":
    main()
