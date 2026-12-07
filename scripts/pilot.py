"""Run two cloud calls and save their real responses and PNGs."""

import json
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from yandex_service import DEFAULT_MODEL, TurnError, download_plot, make_client, run_turn

ROOT = Path(__file__).resolve().parents[1]
MESSAGES = (
    "Построй график синус икс на интервале от минус одного до одного.",
    "Сдвинь его вправо на 2 по x. Интервал и оформление сохрани.",
)


def main():
    settings_path = ROOT / ".streamlit/secrets.toml"
    if not settings_path.is_file():
        raise SystemExit("Для облачного пилота заполните .streamlit/secrets.toml.")
    settings = tomllib.loads(settings_path.read_text(encoding="utf-8"))
    api_key = settings.get("YANDEX_API_KEY", "").strip()
    folder = settings.get("YANDEX_FOLDER_ID", "").strip()
    if not api_key or not folder:
        raise SystemExit("Для облачного пилота нужны YANDEX_API_KEY и YANDEX_FOLDER_ID.")
    model = settings.get("YANDEX_MODEL_URI", "").strip() or f"gpt://{folder}/{DEFAULT_MODEL}"
    instructions = (ROOT / "prompts/system.txt").read_text(encoding="utf-8")
    run_name = uuid4().hex[:12]
    output = ROOT / "results/local" / f"pilot-{run_name}"
    output.mkdir(parents=True)
    print(f"Материалы пилота сохраняются в {output}", flush=True)

    previous_response_id = None
    with make_client(api_key, folder) as client:
        for step, message in enumerate(MESSAGES, start=1):
            record = {
                "step": step,
                "time_utc": datetime.now(timezone.utc).isoformat(),
                "model_uri": model,
                "instructions": instructions,
                "message": message,
                "previous_response_id": previous_response_id,
            }
            record_file = output / f"step-{step}.json"
            try:
                result = run_turn(client, model, instructions, message, previous_response_id)
            except TurnError as error:
                record.update(response_id=error.response_id, error=str(error), raw=error.raw)
                record_file.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
                raise SystemExit(str(error)) from None
            previous_response_id = result.response_id
            files = []
            for index, plot in enumerate(result.files, start=1):
                download_plot(client, plot)
                name = None
                if plot.data is not None:
                    name = f"step-{step}-{index}.png"
                    (output / name).write_bytes(plot.data)
                files.append({"file_id": plot.file_id, "local_file": name, "error": plot.error})
            if result.code:
                (output / f"step-{step}.py").write_text(result.code, encoding="utf-8")
            record.update(
                response_id=result.response_id,
                files=files,
                text=result.text,
                code=result.code,
                logs=result.logs,
                raw=result.raw,
            )
            record_file.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            if not any(item["local_file"] for item in files):
                raise SystemExit(f"Шаг {step}: открываемый PNG не получен. См. {record_file}.")
            print(f"Шаг {step}: {result.response_id}. PNG сохранён.", flush=True)


if __name__ == "__main__":
    main()
