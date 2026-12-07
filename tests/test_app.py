import hashlib
import unittest
from contextlib import nullcontext
from pathlib import Path
from time import time
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from test_yandex_service import make_png
from yandex_service import PlotFile, TurnError, TurnResult

APP = Path(__file__).resolve().parents[1] / "app.py"


class AppTests(unittest.TestCase):
    def create_app(self):
        app = AppTest.from_file(str(APP))
        app.secrets["YANDEX_API_KEY"] = "fixture-only"
        app.secrets["YANDEX_FOLDER_ID"] = "folder-fixture"
        return app.run()

    def button(self, app, label):
        return next(button for button in app.button if button.label == label)

    def test_clarification_edit_download_and_reset(self):
        formatted_answer = (
            "**Готово**\n\n"
            "| x | y |\n| --- | --- |\n| 0 | 0 |\n\n"
            r"Формула \(y=\sin(x-2)\)." "\n\n"
            r"Дополнительно \[y=\sin(x-2)\]" "\n\n"
            "[Скачать PNG](sandbox:/app/output/sin.png)"
        )

        def answer(_client, _model, _instructions, message, _previous, *, file_ids):
            if message == "Вправо":
                file = PlotFile("file1", "sin.png", data=make_png())
                return TurnResult("r2", formatted_answer, "plot()", "", [file], {})
            return TurnResult("r1", "В какую сторону?", "", "", [], {})

        with (
            patch("yandex_service.make_client", return_value=nullcontext(object())),
            patch("yandex_service.run_turn", side_effect=answer) as run,
            patch("yandex_service.download_plot") as download,
        ):
            app = self.create_app()
            self.button(app, "Синус").click().run()
            run.assert_not_called()
            message = "Сдвинь **синус** на 2"
            app.chat_input[0].set_value(message).run()
            self.assertFalse(app.exception)
            self.assertIn(message, [element.value for element in app.markdown])
            self.assertEqual(run.call_args.args[-2], message)
            self.assertIsNone(run.call_args.args[-1])
            self.assertEqual(app.session_state.previous_response_id, "r1")

            instructions = "Обновлённая системная инструкция"
            app.text_area[0].set_value(instructions).run()
            self.assertEqual(run.call_count, 1)
            app.chat_input[0].set_value("Вправо").run()
            self.assertFalse(app.exception)
            self.assertEqual(run.call_args.args[-3:], (instructions, "Вправо", "r1"))
            self.assertEqual(app.session_state.previous_response_id, "r2")
            self.assertEqual(app.session_state.journal[1]["prompt_hash"], hashlib.sha256(instructions.encode()).hexdigest())
            self.assertNotIn("fixture-only", str(app.session_state.journal))
            rendered = next(element for element in app.markdown if element.value.startswith("**Готово**"))
            self.assertIn("| x | y |", rendered.value)
            self.assertIn(r"$y=\sin(x-2)$", rendered.value)
            self.assertIn("$$\n" + r"y=\sin(x-2)" + "\n$$", rendered.value)
            self.assertNotIn("sandbox:", rendered.value)
            self.assertFalse(rendered.proto.allow_html)
            self.assertEqual(app.session_state.journal[1]["text"], formatted_answer)
            buttons = {button.proto.label: button.proto for button in app.get("download_button")}
            self.assertTrue(buttons["Скачать sin.png"].ignore_rerun)
            self.assertEqual(download.call_count, 1)
            app.run()
            self.assertEqual(run.call_count, 2)
            self.assertEqual(download.call_count, 1)

            original_dialog = app.session_state.dialog_id
            app.checkbox[0].set_value(True).run()
            self.button(app, "Новый диалог").click().run()
            self.assertFalse(app.exception)
            self.assertNotEqual(app.session_state.dialog_id, original_dialog)
            self.assertEqual(app.session_state.turns, [])
            self.assertIsNone(app.session_state.previous_response_id)
            self.assertEqual(app.session_state.instructions, instructions)
            self.assertEqual(len(app.session_state.journal), 2)
            app.chat_input[0].set_value("Добавь ещё косинус").run()
            self.assertIsNone(run.call_args.args[-1])

    def test_attachments_follow_the_current_dialog_without_reuploading(self):
        expires_at = int(time()) + 3600
        with (
            patch("yandex_service.make_client", return_value=nullcontext(object())),
            patch("yandex_service.upload_attachment", side_effect=[("csv1", expires_at), ("csv2", expires_at)]) as upload,
            patch("yandex_service.run_turn", return_value=TurnResult("r", "Что построить?", "", "", [], {})) as run,
        ):
            app = self.create_app()
            app.chat_input[0].upload("first.csv", b"x,y\n1,4").upload("second.csv", b"x,y\n2,5").run()
            self.assertFalse(app.exception)
            self.assertEqual(run.call_args.kwargs["file_ids"], ("csv1", "csv2"))
            self.assertIn("Я приложил файлы", run.call_args.args[-2])
            self.assertEqual([a["name"] for a in app.session_state.journal[0]["attachments"]], ["first.csv", "second.csv"])
            self.assertIn("📎 first.csv", [element.value for element in app.text])
            self.assertNotIn("x,y", str(app.session_state.journal))

            app.chat_input[0].set_value("Построй график по обоим файлам").run()
            self.assertEqual(run.call_args.kwargs["file_ids"], ("csv1", "csv2"))
            self.assertEqual(run.call_args.args[-1], "r")
            self.assertEqual(upload.call_count, 2)

            app.checkbox[0].set_value(True).run()
            self.button(app, "Новый диалог").click().run()
            app.chat_input[0].set_value("Построй синус").run()
            self.assertEqual(run.call_args.kwargs["file_ids"], ())

    def test_failed_attachment_upload_does_not_send_the_message(self):
        with (
            patch("yandex_service.make_client", return_value=nullcontext(object())),
            patch("yandex_service.upload_attachment", side_effect=TurnError("Не удалось загрузить CSV.")),
            patch("yandex_service.run_turn") as run,
        ):
            app = self.create_app()
            app.chat_input[0].upload("data.csv", b"x,y\n1,2").set_value("Построй график").run()
            self.assertFalse(app.exception)
            run.assert_not_called()
            self.assertIsNone(app.session_state.previous_response_id)
            self.assertEqual(app.session_state.journal[0]["status"], "failed")

    def test_pending_response_and_png_retry_do_not_regenerate(self):
        plot = PlotFile("file1", "sin.png")
        result = TurnResult("r1", "Готово", "", "", [plot], {})

        def download(_client, artifact):
            if artifact.error:
                artifact.data = make_png()
                artifact.error = None
            else:
                artifact.error = "HTTP 503"

        with (
            patch("yandex_service.make_client", return_value=nullcontext(object())),
            patch("yandex_service.run_turn", side_effect=TurnError("Тайм-аут", response_id="r1", recoverable=True)) as run,
            patch("yandex_service.recover_turn", return_value=result) as recover,
            patch("yandex_service.download_plot", side_effect=download) as files,
        ):
            app = self.create_app()
            app.chat_input[0].set_value("Построй синус").run()
            self.assertIsNone(app.session_state.previous_response_id)
            self.assertTrue(app.chat_input[0].proto.disabled)
            self.button(app, "Проверить статус ответа").click().run()
            self.assertEqual(recover.call_args.args[1], "r1")
            self.assertEqual(app.session_state.previous_response_id, "r1")
            self.button(app, "Повторить загрузку PNG").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(files.call_count, 2)
            record, = app.session_state.journal
            self.assertTrue(record["files"][0]["downloaded"])
            self.assertEqual(
                [item["event"] for item in record["events"]],
                ["response_error", "file_download_failed", "file_download_retry"],
            )
