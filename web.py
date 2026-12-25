"""Локальное веб-приложение: чат с Викой в браузере.

Сервер работает на стандартной библиотеке (без Flask/FastAPI), слушает
только localhost и отдаёт одну страницу + JSON API:

    GET  /            — интерфейс
    GET  /api/status  — состояние (язык, режим, модель)
    POST /api/ask     — {"question": "...", ...} -> ответ и источники

Настройки можно менять на лету: язык, число статей, top-k и нейросетевой
режим приходят вместе с вопросом и применяются к общему экземпляру WikiNeuro.
"""

from __future__ import annotations

import hmac
import html
import json
import re
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlparse

from . import legal
from .app import AskResult, WikiNeuro
from .wiki_api import WikiError

UI_PATH = Path(__file__).with_name("ui.html")
LANDING_PATH = Path(__file__).with_name("landing_v2.html")
PRIVACY_PATH = Path(__file__).with_name("privacy.html")
CONSENT_PATH = Path(__file__).with_name("consent.html")
YANDEX_VERIFY_PATH = Path(__file__).with_name("yandex_e1b0d599c5854990.html")
VIKA360_MOCKUP_PATH = Path(__file__).with_name("vika360-mockup.jpg")
MINIAPP_PATH = Path(__file__).with_name("miniapp.html")
MAX_BODY = 200_000
LANG_RE = re.compile(r"^[a-z]{2,3}(?:-[a-z]{2,8})?$")
PASS_COOKIE = "vika_pass"

LOGIN_PAGE = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<title>Вика AI 2.0 — вход</title>
<style>
  :root {{ --bg:#070b14; --panel:#111827; --line:rgba(255,255,255,.12);
           --text:#e9eefc; --muted:#93a0ba; --accent:#7aa2ff; --danger:#ff8f8f; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; min-height:100vh; display:grid; place-items:center;
         font-family:"Segoe UI",system-ui,-apple-system,sans-serif; color:var(--text);
         background:radial-gradient(700px 500px at 50% -10%,#1b2a4a,#070b14 70%); }}
  .card {{ width:min(92vw,380px); padding:32px; border-radius:20px;
          background:var(--panel); border:1px solid var(--line);
          box-shadow:0 24px 60px rgba(0,0,0,.45); }}
  h1 {{ margin:0 0 6px; font-size:24px; }}
  h1 span {{ color:var(--accent); }}
  p {{ margin:0 0 20px; color:var(--muted); font-size:14px; line-height:1.5; }}
  input {{ width:100%; padding:12px 14px; border-radius:12px; font-size:15px;
          color:var(--text); background:#0b1220; border:1px solid var(--line);
          outline:none; }}
  input:focus {{ border-color:var(--accent); }}
  button {{ width:100%; margin-top:14px; padding:12px 14px; border:0; border-radius:12px;
           font-size:15px; font-weight:600; color:#07101f; background:linear-gradient(135deg,#7aa2ff,#5eead4);
           cursor:pointer; }}
  .err {{ min-height:20px; margin-top:12px; color:var(--danger); font-size:13px; }}
</style>
</head>
<body>
<form class="card" method="post" action="/login">
  <h1>Вика <span>AI 2.0</span></h1>
  <p>Введите пароль, чтобы открыть чат. Пароль выдаётся вместе со ссылкой
     при запуске туннеля.</p>
  <input type="password" name="password" placeholder="Пароль" autofocus autocomplete="current-password">
  <button type="submit">Войти</button>
  <div class="err">{error}</div>
</form>
</body>
</html>
"""



def result_as_dict(result: AskResult) -> dict:
    return {
        "question": result.question,
        "answer": result.answer.text,
        "engine": result.answer.engine,
        "retriever": result.retriever,
        "elapsed_sec": round(result.elapsed, 2),
        "clarification": result.clarification,
        "conversational": result.conversational,
        "search_question": result.search_question,
        "sources": [
            {
                "title": hit.chunk.title,
                "section": hit.chunk.section,
                "url": hit.chunk.url,
                "kind": "web" if hit.chunk.lang == "web" else "wiki",
                "score": round(hit.score, 3),
            }
            for hit in result.sources
        ],
        "context": [
            {
                "title": hit.chunk.title,
                "section": hit.chunk.section,
                "url": hit.chunk.url,
                "kind": "web" if hit.chunk.lang == "web" else "wiki",
                "score": round(hit.score, 3),
                "text": hit.chunk.text[:900],
            }
            for hit in result.hits[:6]
        ],
    }


class Runtime:
    """Общий экземпляр приложения, очередь запросов и прогрев моделей."""

    def __init__(self, app: WikiNeuro, warmup: bool = True) -> None:
        self.app = app
        self.lock = threading.Lock()
        self.warming = bool(warmup and app.neural)
        if self.warming:
            threading.Thread(target=self._warm, name="wikineuro-warmup", daemon=True).start()

    def _warm(self) -> None:
        # Держим блокировку, чтобы первый вопрос не начал вторую загрузку моделей.
        with self.lock:
            try:
                self.app.warmup()
            finally:
                self.warming = False

    def status(self) -> dict:
        data = self.app.describe()
        data["warming"] = self.warming
        return data

    def ask(self, question: str, settings: dict) -> AskResult:
        # Ответ о себе не требует моделей/Википедии и не должен ждать прогрев.
        from .app import IDENTITY_RE, _normalize_history

        history = settings.get("history")
        turns = _normalize_history(history) if isinstance(history, list) else []

        if IDENTITY_RE.search(question.strip()):
            return self.app.ask(question, history=turns)

        with self.lock:
            lang = settings.get("lang")
            if isinstance(lang, str) and LANG_RE.match(lang):
                self.app.configure(lang=lang)
            if isinstance(settings.get("pages"), int):
                self.app.configure(max_pages=max(1, min(8, settings["pages"])))
            if isinstance(settings.get("top_k"), int):
                self.app.configure(top_k=max(1, min(12, settings["top_k"])))
            if isinstance(settings.get("neural"), bool):
                self.app.configure(neural=settings["neural"])
            return self.app.ask(question, history=turns)


def make_handler(runtime: Runtime, token: str | None = None) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "VikaAI/2.0"
        protocol_version = "HTTP/1.1"

        # Не засоряем консоль каждой строкой запроса.
        def log_message(self, fmt: str, *args: object) -> None:  # noqa: A003
            pass

        # ------------------------------------------------------------ пароль
        def _matches(self, value: str | None) -> bool:
            if not token or not value:
                return False
            return hmac.compare_digest(value.encode("utf-8"), token.encode("utf-8"))

        def _cookie_pass(self) -> str | None:
            raw = self.headers.get("Cookie")
            if not raw:
                return None
            for part in raw.split(";"):
                name, _, value = part.strip().partition("=")
                if name == PASS_COOKIE:
                    return value
            return None

        def _authorized(self) -> bool:
            return not token or self._matches(self._cookie_pass())

        def _login_page(self, code: int, error: str = "") -> None:
            page = LOGIN_PAGE.format(error=html.escape(error))
            self._send(code, page.encode("utf-8"), "text/html; charset=utf-8")

        def _set_pass_and_redirect(self) -> None:
            self.send_response(303)
            self.send_header("Location", "/")
            self.send_header(
                "Set-Cookie",
                f"{PASS_COOKIE}={token}; Path=/; HttpOnly; SameSite=Lax; Max-Age=31536000",
            )
            self.send_header("Content-Length", "0")
            self.end_headers()

        # ------------------------------------------------------------ ответы
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _json(self, code: int, data: dict) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self._send(code, body, "application/json; charset=utf-8")

        def do_HEAD(self) -> None:  # noqa: N802
            # Health-check хостинга: отвечаем статусом, без тела.
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if token:
                key = parse_qs(parsed.query).get("k", [None])[0]
                if key is not None:
                    if self._matches(key):
                        self._set_pass_and_redirect()
                    else:
                        self._login_page(403, "Неверный пароль.")
                    return
                if not self._authorized():
                    if path.startswith("/api/"):
                        self._json(401, {"error": "Нужен пароль."})
                    else:
                        self._login_page(401)
                    return

            if path in ("/", "/index.html", "/chat", "/app"):
                try:
                    page = legal.render_page(UI_PATH.name).encode("utf-8")
                except OSError:
                    self._json(500, {"error": "Файл интерфейса не найден."})
                    return
                self._send(200, page, "text/html; charset=utf-8")
            elif path in ("/landing", "/site"):
                try:
                    page = legal.render_page(LANDING_PATH.name).encode("utf-8")
                except OSError:
                    self._json(500, {"error": "Файл лендинга не найден."})
                    return
                self._send(200, page, "text/html; charset=utf-8")
            elif path in ("/privacy", "/privacy-policy"):
                try:
                    page = legal.render_page(PRIVACY_PATH.name).encode("utf-8")
                except OSError:
                    self._json(500, {"error": "Файл политики конфиденциальности не найден."})
                    return
                self._send(200, page, "text/html; charset=utf-8")
            elif path == "/consent":
                try:
                    page = legal.consent_page_html().encode("utf-8")
                except OSError:
                    self._json(500, {"error": "Файл согласия на обработку ПДн не найден."})
                    return
                self._send(200, page, "text/html; charset=utf-8")
            elif path == "/cookies":
                try:
                    page = legal.render_page("cookies.html").encode("utf-8")
                except OSError:
                    self._json(500, {"error": "Файл страницы о cookie не найден."})
                    return
                self._send(200, page, "text/html; charset=utf-8")
            elif path == "/api/status":
                self._json(200, runtime.status())
            elif path == "/yandex_e1b0d599c5854990.html":
                try:
                    page = YANDEX_VERIFY_PATH.read_bytes()
                except OSError:
                    self._json(404, {"error": "Файл не найден."})
                    return
                self._send(200, page, "text/html; charset=utf-8")
            elif path == "/vika360-mockup.jpg":
                try:
                    img = VIKA360_MOCKUP_PATH.read_bytes()
                except OSError:
                    self._json(404, {"error": "Файл не найден."})
                    return
                self._send(200, img, "image/jpeg")
            elif path == "/360":
                try:
                    page = legal.render_page("360.html").encode("utf-8")
                except OSError:
                    self._json(500, {"error": "Файл страницы 360 не найден."})
                    return
                self._send(200, page, "text/html; charset=utf-8")
            elif path in ("/miniapp", "/vika360-mini"):
                try:
                    page = legal.render_page(MINIAPP_PATH.name).encode("utf-8")
                except OSError:
                    self._json(500, {"error": "Файл мини-приложения не найден."})
                    return
                self._send(200, page, "text/html; charset=utf-8")
            elif path == "/favicon.ico":
                self._send(204, b"", "image/x-icon")
            else:
                self._json(404, {"error": "Не найдено."})

        def _handle_login(self) -> None:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length <= 0 or length > MAX_BODY:
                self._login_page(400, "Введите пароль.")
                return

            try:
                form = parse_qs(self.rfile.read(length).decode("utf-8"))
            except UnicodeDecodeError:
                self._login_page(400, "Введите пароль.")
                return

            password = (form.get("password") or [""])[0]
            if self._matches(password):
                self._set_pass_and_redirect()
            else:
                self._login_page(403, "Неверный пароль.")

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path

            if path == "/login" and token:
                self._handle_login()
                return

            if not self._authorized():
                self._json(401, {"error": "Нужен пароль."})
                return

            if path == "/api/contact":
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    length = 0
                if length <= 0 or length > MAX_BODY:
                    self._json(400, {"ok": False, "error": "Некорректный запрос."})
                    return
                try:
                    payload = json.loads(self.rfile.read(length).decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    self._json(400, {"ok": False, "error": "Некорректный JSON."})
                    return
                try:
                    data = legal.validate_contact(payload)
                except ValueError as exc:
                    self._json(400, {"ok": False, "error": str(exc)})
                    return
                self._json(200, {"ok": True, "mailto": legal.contact_mailto(data)})
                return

            if path != "/api/ask":
                self._json(404, {"error": "Не найдено."})
                return

            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length <= 0 or length > MAX_BODY:
                self._json(400, {"error": "Некорректный запрос."})
                return

            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                self._json(400, {"error": "Некорректный JSON."})
                return
            if not isinstance(payload, dict):
                self._json(400, {"error": "Некорректный запрос."})
                return

            question = str(payload.get("question", "")).strip()
            if not question:
                self._json(400, {"error": "Пустой вопрос."})
                return
            if len(question) > 1000:
                self._json(400, {"error": "Слишком длинный вопрос (максимум 1000 символов)."})
                return

            try:
                result = runtime.ask(question, payload)
            except (LookupError, WikiError, ValueError) as exc:
                self._json(200, {"question": question, "error": str(exc)})
                return
            except Exception as exc:  # noqa: BLE001 — показываем ошибку в интерфейсе
                self._json(
                    500,
                    {"question": question, "error": f"{type(exc).__name__}: {exc}"},
                )
                return

            self._json(200, result_as_dict(result))

    return Handler


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    # Прокси и health-check облачных хостингов часто обрывают соединение,
    # не дожидаясь ответа. Такие обрывы — норма, а не ошибка сервера,
    # поэтому не засоряем лог трассировками.
    def handle_error(self, request, client_address) -> None:  # noqa: ANN001
        exc = sys.exc_info()[1]
        if isinstance(
            exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)
        ):
            return
        super().handle_error(request, client_address)


def serve(
    app: WikiNeuro,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    warmup: bool = True,
    token: str | None = None,
    on_ready: "Callable[[], None] | None" = None,
) -> int:
    """Запускает локальный сервер. Возвращает код выхода."""
    runtime = Runtime(app, warmup=warmup)
    handler = make_handler(runtime, token=token)

    try:
        server = _Server((host, port), handler)
    except OSError as exc:
        print(f"\nНе удалось занять {host}:{port} — {exc}")
        print("Попробуйте другой порт: python main.py --web --port 8080")
        return 1

    url = f"http://{host}:{port}/"
    print(f"  · приложение: {url}")
    if token:
        print("  · доступ защищён паролем (он есть в публичной ссылке)")
    print("  · остановить: Ctrl+C")

    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    if on_ready is not None:
        try:
            on_ready()
        except Exception as exc:  # noqa: BLE001
            print(f"  ! Не удалось запустить туннель: {exc}")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nДо встречи!")
    finally:
        server.server_close()
    return 0
