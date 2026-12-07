"""A Streamlit chat for drawing and editing mathematical graphs."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from yandex_service import DEFAULT_MODEL, TurnError, download_plot, make_client, recover_turn, run_turn

PROMPT_DIR = Path(__file__).with_name("prompts")


def read_prompt(version):
    return (PROMPT_DIR / f"{version}.txt").read_text(encoding="utf-8")


def now():
    return datetime.now(timezone.utc).isoformat()


def connection_settings():
    try:
        api_key = st.secrets.get("YANDEX_API_KEY", "").strip()
        folder = st.secrets.get("YANDEX_FOLDER_ID", "").strip()
        override = st.secrets.get("YANDEX_MODEL_URI", "").strip()
    except (StreamlitSecretNotFoundError, TypeError, AttributeError):
        return None
    if not api_key or not folder:
        return None
    return api_key, folder, override or f"gpt://{folder}/{DEFAULT_MODEL}"


def reset_dialog():
    state = st.session_state
    state.dialog_id = uuid4().hex
    state.previous_response_id = None
    state.turns = []
    state.pending = None
    state.confirm_reset = False


def apply_preset():
    st.session_state.instructions = read_prompt(st.session_state.preset)


def new_attempt(message, model):
    state = st.session_state
    instructions = state.instructions
    record = {
        "attempt_id": uuid4().hex,
        "dialog_id": state.dialog_id,
        "time_utc": now(),
        "message": message,
        "instructions": instructions,
        "prompt_hash": hashlib.sha256(instructions.encode("utf-8")).hexdigest(),
        "model_uri": model,
        "previous_response_id": state.previous_response_id,
        "response_id": None,
        "status": "submitted",
        "text": "",
        "code": "",
        "logs": "",
        "files": [],
        "raw": None,
        "error": None,
        "events": [],
    }
    turn = {"record": record, "files": [], "streamed_code": ()}
    state.turns.append(turn)
    state.journal.append(record)
    return turn


def update_file_records(turn):
    turn["record"]["files"] = [
        {"id": plot.file_id, "name": plot.name, "downloaded": plot.data is not None, "error": plot.error}
        for plot in turn["files"]
    ]


def record_event(record, event, **details):
    record["events"].append({"time_utc": now(), "event": event, **details})


def finish_turn(turn, result, client):
    state = st.session_state
    record = turn["record"]
    record.update(
        response_id=result.response_id,
        status="completed",
        text=result.text,
        code=result.code,
        logs=result.logs,
        raw=result.raw,
        error=None,
    )
    state.previous_response_id = result.response_id
    state.pending = None
    turn["files"] = result.files
    for plot in result.files:
        download_plot(client, plot)
        if plot.error:
            record_event(record, "file_download_failed", file_id=plot.file_id, error=plot.error)
    update_file_records(turn)


def fail_turn(turn, error):
    record = turn["record"]
    record.update(
        response_id=error.response_id,
        status="awaiting_status" if error.recoverable else "failed",
        error=str(error),
    )
    if error.raw is not None:
        record["raw"] = error.raw
    if error.code:
        record["code"] = "\n\n".join(code for _, code in sorted(error.code))
    record_event(record, "response_error", error=str(error))
    turn["streamed_code"] = error.code
    st.session_state.pending = turn if error.recoverable else None


def render_turn(turn, settings):
    record = turn["record"]
    attempt_id = record["attempt_id"]
    with st.chat_message("user"):
        st.text(record["message"])
    with st.chat_message("assistant"):
        if record["text"]:
            st.text(record["text"])
        if record["error"]:
            st.warning(record["error"])
        if record["response_id"]:
            st.caption(f"ID ответа · {record['response_id']}")
        if record["status"] == "completed" and not turn["files"]:
            st.caption("К этому ответу PNG не приложен.")
        for index, plot in enumerate(turn["files"]):
            if plot.data is not None:
                st.image(plot.data, width="stretch")
                st.download_button(
                    f"Скачать {plot.name}",
                    plot.data,
                    file_name=plot.name,
                    mime="image/png",
                    key=f"download-{attempt_id}-{index}",
                    on_click="ignore",
                )
            elif plot.error:
                st.warning(f"Не удалось загрузить {plot.name}: {plot.error}.")
                if st.button(
                    "Повторить загрузку PNG",
                    key=f"retry-{attempt_id}-{index}",
                    disabled=settings is None,
                ):
                    with st.spinner("Загружаем PNG…"), make_client(*settings[:2]) as client:
                        download_plot(client, plot)
                    record_event(record, "file_download_retry", file_id=plot.file_id, error=plot.error)
                    update_file_records(turn)
                    st.rerun()
        if record["code"] or record["logs"]:
            with st.expander("Код Python и вывод"):
                if record["code"]:
                    st.code(record["code"], language="python")
                    st.download_button(
                        "Скачать код Python",
                        record["code"],
                        file_name="plot.py",
                        mime="text/x-python",
                        key=f"code-{attempt_id}",
                        on_click="ignore",
                    )
                if record["logs"]:
                    st.text(record["logs"])


def render_sidebar(settings):
    state = st.session_state
    with st.sidebar:
        st.header("Настройки")
        if settings:
            st.caption(f"Модель · {settings[2].rsplit('/', 1)[-1]}")
        st.selectbox("Версия промпта", ("P0", "P1", "P2"), index=1, key="preset")
        st.button("Загрузить версию в редактор", on_click=apply_preset)
        st.text_area("Системная инструкция", key="instructions", height=280)
        if state.turns:
            st.checkbox("Я сохранил нужные PNG и код", key="confirm_reset")
        st.button(
            "Новый диалог",
            on_click=reset_dialog,
            disabled=bool(state.turns) and not state.confirm_reset,
        )
        if state.journal:
            journal = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in state.journal)
            st.download_button(
                "Скачать журнал сеанса",
                journal,
                file_name="dialogues.jsonl",
                mime="application/x-ndjson",
                on_click="ignore",
            )


def main():
    st.set_page_config(page_title="Графики по описанию", page_icon="📈")
    state = st.session_state
    if "dialog_id" not in state:
        state.journal = []
        state.instructions = read_prompt("system")
        reset_dialog()

    settings = connection_settings()
    render_sidebar(settings)
    st.title("Графики по описанию")
    if settings is None:
        st.info("Укажите ключ и ID каталога Яндекса в .streamlit/secrets.toml. Шаблон есть в secrets.example.toml.")
    if not state.turns:
        st.write("Опишите график обычными словами, затем уточняйте его в том же диалоге.")
        st.caption("Например, построй график синус икс на интервале от −1 до 1.")

    for turn in state.turns:
        render_turn(turn, settings)

    if state.pending and st.button("Проверить статус ответа", disabled=settings is None):
        turn = state.pending
        with st.spinner("Проверяем статус в Yandex AI Studio…"), make_client(*settings[:2]) as client:
            try:
                result = recover_turn(client, turn["record"]["response_id"], turn["streamed_code"])
            except TurnError as error:
                fail_turn(turn, error)
            else:
                finish_turn(turn, result, client)
        st.rerun()

    message = st.chat_input(
        "Что построить или изменить?",
        key=f"message-{state.dialog_id}",
        disabled=settings is None or state.pending is not None,
    )
    if message and message.strip():
        if not state.instructions.strip():
            st.warning("Введите системную инструкцию в настройках.")
            return
        turn = new_attempt(message.strip(), settings[2])
        record = turn["record"]
        with st.chat_message("user"):
            st.text(record["message"])
        with st.chat_message("assistant"), st.spinner("Строим график или уточняем задачу…"):
            with make_client(*settings[:2]) as client:
                try:
                    result = run_turn(
                        client,
                        record["model_uri"],
                        record["instructions"],
                        record["message"],
                        record["previous_response_id"],
                    )
                except TurnError as error:
                    fail_turn(turn, error)
                else:
                    finish_turn(turn, result, client)
        st.rerun()


if __name__ == "__main__":
    main()
