import json
import unittest
from io import BytesIO
from unittest.mock import patch

import httpx
from openai import OpenAI
from PIL import Image

import yandex_service as service


def make_png():
    buffer = BytesIO()
    Image.new("RGB", (20, 10), color="white").save(buffer, "PNG")
    return buffer.getvalue()


def response_document(response_id, status, *, plot=False):
    content = {"type": "output_text", "text": "Результат", "annotations": []}
    output = [{"type": "message", "id": "m1", "role": "assistant", "status": "completed", "content": [content]}]
    if plot:
        citation = {
            "type": "container_file_citation",
            "file_id": "file1",
            "filename": "/mnt/data/sin.png",
            "container_id": "container1",
            "start_index": 0,
            "end_index": 1,
        }
        content["annotations"] = [citation, citation]
        output.insert(
            0,
            {
                "type": "code_interpreter_call",
                "id": "call1",
                "container_id": "container1",
                "status": "completed",
                "code": None,
                "outputs": [{"type": "logs", "logs": "ok"}],
            },
        )
    return {"id": response_id, "status": status, "output": output, "object": "response"}


def stream(*events):
    content = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    return httpx.Response(200, text=content, headers={"content-type": "text/event-stream"})


def event(kind, response):
    return {"type": kind, "response": response, "sequence_number": 0}


def mock_client(handler):
    return OpenAI(
        api_key="fixture-only",
        project="folder-fixture",
        base_url=service.API_URL,
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


class YandexServiceTests(unittest.TestCase):
    def test_file_upload_and_attachment_payload(self):
        requests = []

        def handler(request):
            requests.append(request)
            if request.url.path == "/v1/files":
                return httpx.Response(200, json={
                    "id": "csv1", "object": "file", "filename": "points.csv", "purpose": "user_data",
                    "bytes": 7, "status": "uploaded", "created_at": 1, "expires_at": 86_401,
                })
            return stream(event("response.completed", response_document("r", "completed")))

        with mock_client(handler) as client:
            file_id, expires_at = service.upload_attachment(client, "points.csv", b"x,y\n0,1")
            service.run_turn(client, "model", "P1", "Построй график", "previous", file_ids=(file_id,))
        self.assertEqual(expires_at, 86_401)
        multipart = requests[0].content
        self.assertIn(b'x,y\n0,1', multipart)
        self.assertIn(b'filename="points.csv"', multipart)
        self.assertIn(b"user_data", multipart)
        self.assertIn(b"86400", multipart)
        submit = json.loads(requests[1].content)
        self.assertEqual(submit["previous_response_id"], "previous")
        self.assertEqual(submit["tools"], [
            {"type": "code_interpreter", "container": {"type": "auto", "file_ids": ["csv1"]}}
        ])

    def test_png_and_context_round_trip_uses_yandex_endpoints(self):
        requests = []
        png = make_png()

        def handler(request):
            requests.append(request)
            if request.method == "GET":
                self.assertEqual(request.url.path, "/v1/files/file1/content")
                return httpx.Response(200, content=png)
            data = json.loads(request.content)
            if data["input"] == "Сдвинь синус на 2":
                return stream(event("response.completed", response_document("r1", "completed")))
            code = {
                "type": "response.code_interpreter_call_code.done",
                "code": "print('fixture')",
                "item_id": "call1",
                "output_index": 0,
                "sequence_number": 1,
            }
            return stream(code, event("response.completed", response_document("r2", "completed", plot=True)))

        with mock_client(handler) as client:
            clarification = service.run_turn(client, "model", "P1", "Сдвинь синус на 2")
            self.assertEqual(clarification.files, [])
            answer = service.run_turn(client, "model", "P2", "Вправо", clarification.response_id)
            self.assertEqual(answer.code, "print('fixture')")
            self.assertEqual(answer.logs, "ok")
            self.assertEqual(len(answer.files), 1)
            plot = answer.files[0]
            service.download_plot(client, plot)

        self.assertEqual(plot.name, "sin.png")
        self.assertEqual(plot.data, png)
        first, second = [json.loads(request.content) for request in requests[:2]]
        self.assertNotIn("previous_response_id", first)
        self.assertEqual(second["previous_response_id"], "r1")
        self.assertEqual(second["instructions"], "P2")
        self.assertEqual(second["input"], "Вправо")
        self.assertTrue(second["store"])
        self.assertEqual(second["tools"], [{"type": "code_interpreter", "container": {"type": "auto"}}])
        self.assertEqual(requests[0].url.host, "ai.api.cloud.yandex.net")
        self.assertEqual(requests[0].headers["openai-project"], "folder-fixture")

    def test_interrupted_stream_and_manual_recovery_reuse_id(self):
        routes = []
        statuses = iter(("in_progress", "completed"))

        def handler(request):
            routes.append((request.method, request.url.path))
            if request.method == "POST":
                return stream(event("response.created", response_document("r1", "in_progress")))
            return httpx.Response(200, json=response_document("r1", next(statuses)))

        with mock_client(handler) as client, patch.object(service, "WAIT_SECONDS", 0):
            with self.assertRaises(service.TurnError) as raised:
                service.run_turn(client, "model", "P1", "Построй синус")
            self.assertTrue(raised.exception.recoverable)
            self.assertEqual(raised.exception.response_id, "r1")
            result = service.recover_turn(client, "r1")
            self.assertEqual(result.response_id, "r1")

        self.assertEqual(
            routes,
            [("POST", "/v1/responses"), ("GET", "/v1/responses/r1"), ("GET", "/v1/responses/r1")],
        )

    def test_terminal_failure_retains_raw_response_without_marking_it_recoverable(self):
        def handler(_):
            return stream(event("response.failed", response_document("r2", "failed")))

        with mock_client(handler) as client, self.assertRaises(service.TurnError) as raised:
            service.run_turn(client, "model", "P1", "Построй синус", "r1")

        self.assertFalse(raised.exception.recoverable)
        self.assertEqual(raised.exception.raw["status"], "failed")

    def test_download_retry_and_size_limit(self):
        png = make_png()
        responses = iter((httpx.Response(403), httpx.Response(200, content=png)))
        with mock_client(lambda _: next(responses)) as client:
            plot = service.PlotFile("id", "sin.png")
            service.download_plot(client, plot)
            self.assertEqual(plot.error, "HTTP 403")
            self.assertIsNone(plot.data)
            service.download_plot(client, plot)
            self.assertIsNone(plot.error)
            self.assertEqual(plot.data, png)

        with mock_client(lambda _: httpx.Response(200, content=png)) as client:
            with patch.object(service, "MAX_FILE_BYTES", 8):
                oversized = service.PlotFile("id", "oversized.png")
                service.download_plot(client, oversized)
        self.assertIsNone(oversized.data)
        self.assertIn("20 МиБ", oversized.error)

    def test_wrong_format_and_corrupt_png_are_rejected(self):
        for data in (b"plain text", service.PNG_SIGNATURE + b"bad"):
            with self.subTest(data=data), mock_client(lambda _: httpx.Response(200, content=data)) as client:
                plot = service.PlotFile("id", "sin.png")
                service.download_plot(client, plot)
                self.assertIsNone(plot.data)
                self.assertIsNotNone(plot.error)
