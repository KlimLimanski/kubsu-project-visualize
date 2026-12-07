"""Call Yandex AI Studio and download its plot artifacts."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePosixPath
from time import monotonic, sleep, time

from httpx import HTTPError
from openai import APIError, OpenAI
from PIL import Image

API_URL = "https://ai.api.cloud.yandex.net/v1"
DEFAULT_MODEL = "deepseek-v4.1-flash"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_FILE_MIB = 20
MAX_FILE_BYTES = MAX_FILE_MIB * 1024 * 1024
ATTACHMENT_TTL_SECONDS = 86_400
MAX_IMAGE_PIXELS = 20_000_000
WAIT_SECONDS = 180
REQUEST_SECONDS = 45
POLL_SECONDS = 3
FAILED_STATUSES = {"failed", "cancelled", "incomplete"}


@dataclass
class PlotFile:
    file_id: str
    name: str
    data: bytes | None = None
    error: str | None = None


@dataclass
class TurnResult:
    response_id: str
    text: str
    code: str
    logs: str
    files: list[PlotFile]
    raw: dict


class TurnError(Exception):
    def __init__(
        self, message, *, response_id=None, recoverable=False, raw=None, code=()
    ):
        super().__init__(message)
        self.response_id = response_id
        self.recoverable = recoverable
        self.raw = raw
        self.code = code


def make_client(api_key, folder_id):
    return OpenAI(
        api_key=api_key,
        project=folder_id,
        base_url=API_URL,
        timeout=REQUEST_SECONDS,
        max_retries=0,
    )


def api_error_label(error):
    # SDK error messages can include request or response content.
    status = getattr(error, "status_code", None)
    if status:
        return f"HTTP {status}"
    return type(error).__name__


def upload_attachment(client, name, data):
    """Upload a source file for use in a Code Interpreter container."""
    if not data:
        raise TurnError(f"Файл «{name}» пуст.")
    if len(data) > MAX_FILE_BYTES:
        raise TurnError(f"Файл «{name}» больше {MAX_FILE_MIB} МиБ.")
    try:
        uploaded = client.files.create(
            file=(name, data),
            purpose="user_data",
            expires_after={"anchor": "created_at", "seconds": ATTACHMENT_TTL_SECONDS},
        )
    except (APIError, HTTPError) as error:
        raise TurnError(f"Не удалось загрузить «{name}» в Yandex AI Studio ({api_error_label(error)}).") from None
    if not uploaded.id or getattr(uploaded, "status", None) == "error":
        raise TurnError(f"Yandex AI Studio не приняла файл «{name}».")
    return uploaded.id, getattr(uploaded, "expires_at", None) or int(time()) + ATTACHMENT_TTL_SECONDS


def run_turn(client, model_uri, instructions, message, previous_response_id=None, *, file_ids=()):
    container = {"type": "auto"}
    if file_ids:
        container["file_ids"] = list(file_ids)
    request = {
        "model": model_uri,
        "instructions": instructions,
        "input": message,
        "store": True,
        "tools": [{"type": "code_interpreter", "container": container}],
        "tool_choice": "auto",
        "stream": True,
    }
    if previous_response_id:
        request["previous_response_id"] = previous_response_id

    response_id = None
    streamed_code = {}
    deadline = monotonic() + WAIT_SECONDS
    try:
        with client.responses.create(**request) as stream:
            for event in stream:
                response = getattr(event, "response", None)
                if response is not None:
                    response_id = response.id
                    if response.status in FAILED_STATUSES:
                        raise terminal_error(response, streamed_code)
                    if event.type == "response.completed":
                        return collect_result(response, streamed_code)
                if event.type == "response.code_interpreter_call_code.done":
                    if event.code:
                        streamed_code[event.output_index] = event.code
                if event.type == "error" or monotonic() >= deadline:
                    break
    except (APIError, HTTPError) as error:
        if response_id is None:
            status = api_error_label(error)
            detail = {
                401: " Проверьте API-ключ.",
                403: " Проверьте роли, каталог и доступ к модели.",
                429: " Проверьте квоты и лимиты.",
            }.get(getattr(error, "status_code", None), "")
            raise TurnError(f"Ошибка запроса ({status}).{detail}") from None
        # A dropped stream can leave a running cloud response.
    if response_id is None:
        raise TurnError("API не вернул ID ответа. Статус запроса неизвестен.")

    # Use the same ID even when the stream ended without a final event.
    while True:
        response = retrieve_response(client, response_id, streamed_code)
        if response.status == "completed":
            return collect_result(response, streamed_code)
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TurnError(
                "Истекло ожидание. Обработка в облаке могла продолжиться.",
                response_id=response_id,
                recoverable=True,
                raw=response.model_dump(mode="json"),
                code=tuple(streamed_code.items()),
            )
        sleep(min(POLL_SECONDS, remaining))


def recover_turn(client, response_id, streamed_code=()):
    """Check a previously submitted request without sending another generation."""
    streamed_code = dict(streamed_code)
    response = retrieve_response(client, response_id, streamed_code)
    if response.status != "completed":
        raise TurnError(
            "Ответ ещё обрабатывается. Проверьте статус позже.",
            response_id=response_id,
            recoverable=True,
            raw=response.model_dump(mode="json"),
            code=tuple(streamed_code.items()),
        )
    return collect_result(response, streamed_code)


def retrieve_response(client, response_id, streamed_code):
    try:
        response = client.responses.retrieve(response_id)
    except (APIError, HTTPError) as error:
        raise TurnError(
            f"Статус ответа недоступен ({api_error_label(error)}).",
            response_id=response_id,
            recoverable=True,
            code=tuple(streamed_code.items()),
        ) from None
    if response.status in FAILED_STATUSES:
        raise terminal_error(response, streamed_code)
    return response


def terminal_error(response, streamed_code):
    return TurnError(
        f"Облачный ответ завершился со статусом {response.status}.",
        response_id=response.id,
        raw=response.model_dump(mode="json"),
        code=tuple(streamed_code.items()),
    )


def collect_result(response, streamed_code):
    texts = []
    code = []
    logs = []
    files = {}
    for index, item in enumerate(response.output):
        if item.type == "code_interpreter_call":
            source = getattr(item, "code", None)
            if not source:
                source = streamed_code.get(index)
            if source:
                code.append(source)
            for output in item.outputs or []:
                value = getattr(output, "logs", None)
                if value:
                    logs.append(value)
        elif item.type == "message":
            for content in item.content:
                value = getattr(content, "text", None) or getattr(content, "refusal", None)
                if value:
                    texts.append(value)
                for annotation in getattr(content, "annotations", None) or []:
                    if annotation.type == "container_file_citation":
                        name = PurePosixPath(annotation.filename.replace("\\", "/")).name
                        files.setdefault(
                            annotation.file_id,
                            PlotFile(annotation.file_id, name or "plot.png"),
                        )
    return TurnResult(
        response.id,
        "\n\n".join(texts),
        "\n\n".join(code or [streamed_code[i] for i in sorted(streamed_code)]),
        "\n\n".join(logs),
        list(files.values()),
        response.model_dump(mode="json"),
    )


def download_plot(client, plot):
    """Populate one cited PNG in memory through the Yandex Files API."""
    try:
        data = bytearray()
        deadline = monotonic() + REQUEST_SECONDS
        with client.files.with_streaming_response.content(plot.file_id) as response:
            for chunk in response.iter_bytes(chunk_size=64 * 1024):
                if monotonic() >= deadline:
                    raise ValueError("истекло время загрузки PNG")
                if len(data) + len(chunk) > MAX_FILE_BYTES:
                    raise ValueError("файл больше 20 МиБ")
                data.extend(chunk)
        if not data.startswith(PNG_SIGNATURE):
            raise ValueError("сервис вернул файл в другом формате")
        with Image.open(BytesIO(data), formats=["PNG"]) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("слишком большое разрешение PNG")
            image.verify()
        plot.data = bytes(data)
        plot.error = None
    except (APIError, HTTPError) as error:
        plot.error = api_error_label(error)
    except ValueError as error:
        plot.error = str(error)
    except (OSError, SyntaxError, Image.DecompressionBombError):
        plot.error = "повреждённый или слишком большой PNG"
