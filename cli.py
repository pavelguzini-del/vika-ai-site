"""Командная строка: `python main.py "вопрос"` и интерактивный режим."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import textwrap
from typing import Sequence

from . import __version__
from .app import AskResult, WikiNeuro
from .wiki_api import DEFAULT_CACHE, WikiError

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"

COLOR = (
    os.getenv("NO_COLOR") is None
    and hasattr(sys.stdout, "isatty")
    and sys.stdout.isatty()
)

WIDTH = 74


def _c(code: str, text: str) -> str:
    return f"{code}{text}{RESET}" if COLOR else text


def _rule(char: str = "─") -> None:
    print(_c(DIM, char * WIDTH))


def _step(message: str) -> None:
    print(_c(DIM, f"  · {message}"))


def _setup_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(  # type: ignore[attr-defined]
                encoding="utf-8", errors="replace", line_buffering=True
            )
        except (AttributeError, ValueError):
            pass


# ------------------------------------------------------------------- вывод
def print_result(result: AskResult, show_context: bool = False) -> None:
    _rule("━")
    print(f"{_c(BOLD, 'Вопрос:')} {result.question}")
    _rule("━")

    print(f"\n{_c(BOLD + GREEN, 'Ответ')}\n")
    for paragraph in result.answer.text.split("\n"):
        print(textwrap.fill(paragraph, width=WIDTH) if paragraph.strip() else "")

    sources = result.sources
    if sources:
        print(f"\n{_c(BOLD, 'Источники')}")
        for i, hit in enumerate(sources, 1):
            score = f"совпадение {hit.score:.2f}"
            print(f"  [{i}] {hit.chunk.citation}  {_c(DIM, score)}")
            if hit.chunk.url:
                print(f"      {_c(CYAN, hit.chunk.url)}")

    if show_context:
        print(f"\n{_c(BOLD, 'Найденные фрагменты')}")
        for i, hit in enumerate(result.hits, 1):
            print(f"\n{_c(BOLD, f'[{i}]')} {hit.chunk.citation} {_c(DIM, f'({hit.score:.3f})')}")
            snippet = hit.chunk.text.replace("\n", " ")
            print(_c(DIM, textwrap.fill(snippet[:600] + ("…" if len(snippet) > 600 else ""),
                                        width=WIDTH, initial_indent="    ",
                                        subsequent_indent="    ")))

    print(
        _c(
            DIM,
            f"\nдвижок: {result.retriever} + {result.answer.engine} · "
            f"источников: {len(result.pages)} · фрагментов: {len(result.chunks)} · "
            f"{result.elapsed:.1f} c",
        )
    )


def result_as_dict(result: AskResult) -> dict:
    return {
        "question": result.question,
        "answer": result.answer.text,
        "engine": result.answer.engine,
        "retriever": result.retriever,
        "elapsed_sec": round(result.elapsed, 3),
        "clarification": result.clarification,
        "conversational": result.conversational,
        "search_question": result.search_question,
        "sources": [
            {
                "title": hit.chunk.title,
                "section": hit.chunk.section,
                "url": hit.chunk.url,
                "kind": "web" if hit.chunk.lang == "web" else "wiki",
                "score": round(hit.score, 4),
            }
            for hit in result.sources
        ],
    }


# ------------------------------------------------------------------- режимы
def ask_once(app: WikiNeuro, question: str, args: argparse.Namespace) -> int:
    try:
        result = app.ask(question, on_step=None if args.json or args.quiet else _step)
    except (LookupError, WikiError, ValueError) as exc:
        if args.json:
            print(
                json.dumps(
                    {"question": question, "error": str(exc)},
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print(_c(YELLOW, f"\nНе получилось: {exc}"))
        return 1

    if args.json:
        print(json.dumps(result_as_dict(result), ensure_ascii=False, indent=2))
    else:
        print_result(result, show_context=args.context)
    return 0


def interactive(app: WikiNeuro, args: argparse.Namespace) -> int:
    print(_c(BOLD + CYAN, "Вика AI 2.0 (vikaai.ru)") + _c(DIM, f" · интернет + Википедия ({app.lang}) + нейросеть"))
    print(_c(DIM, "Введите вопрос. Команды: :lang en, :pages 3, :top 4, :context, :help, выход\n"))

    show_context = args.context
    while True:
        try:
            line = input(_c(BOLD, "Вопрос > ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not line:
            continue
        if line.lower() in {"выход", "exit", "quit", ":q", ":quit"}:
            break
        if line.startswith(":"):
            parts = line[1:].split()
            command = parts[0].lower() if parts else ""
            value = parts[1] if len(parts) > 1 else ""

            if command == "help":
                print(_c(DIM, ":lang <код> — язык Википедии (ru, en, de…)\n"
                              ":pages <n> — сколько статей загружать\n"
                              ":top <n> — сколько фрагментов отдавать нейросети\n"
                              ":context — показать найденные фрагменты\n"
                              "выход — завершить"))
            elif command == "lang" and value:
                app = _rebuild(app, args, lang=value)
                print(_c(DIM, f"Язык: {app.lang}"))
            elif command == "pages" and value.isdigit():
                args.pages = int(value)
                app = _rebuild(app, args, max_pages=args.pages)
            elif command == "top" and value.isdigit():
                args.top_k = int(value)
                app = _rebuild(app, args, top_k=args.top_k)
            elif command == "context":
                show_context = not show_context
                print(_c(DIM, f"Показ фрагментов: {'вкл' if show_context else 'выкл'}"))
            else:
                print(_c(YELLOW, "Неизвестная команда. :help — список."))
            continue

        try:
            result = app.ask(line, on_step=_step)
        except (LookupError, WikiError, ValueError) as exc:
            print(_c(YELLOW, f"\nНе получилось: {exc}\n"))
            continue
        except KeyboardInterrupt:
            print()
            continue
        print()
        print_result(result, show_context=show_context)
        print()

    print(_c(DIM, "До встречи!"))
    return 0


def _rebuild(app: WikiNeuro, args: argparse.Namespace, **changes) -> WikiNeuro:
    params = dict(
        lang=app.lang,
        neural=app.neural,
        max_pages=app.max_pages,
        top_k=app.top_k,
        llm=app.llm,
        chunk_chars=app.chunk_chars,
        cache_dir=args.cache_dir,
        embed_model=args.embed_model,
        qa_model=args.model,
        use_cache=app.use_cache,
        full_answer=app.full_answer,
        web=app.web_search is not None,
        free_llm=app.llm_client is not None,
        max_web_pages=app.max_web_pages,
    )
    params.update(changes)
    return WikiNeuro(**params)


# --------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wiki-neuro",
        description="Вика AI 2.0 — отвечает на вопросы по Википедии и открытому интернету.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(
            """\
            примеры:
              python main.py "почему небо голубое"
              python main.py --web                        # приложение в браузере
              python main.py "кто изобрёл телескоп" --lang en --top-k 6
              python main.py --lang en --context          # интерактивный режим
              python main.py "что такое энтропия" --json
            """
        ),
    )
    parser.add_argument("question", nargs="*", help="вопрос; без него — интерактивный режим")
    parser.add_argument("--lang", default="ru", help="язык Википедии (по умолчанию ru)")
    parser.add_argument("--pages", type=int, default=3, help="сколько статей загружать (3)")
    parser.add_argument("--top-k", type=int, default=4, help="сколько фрагментов анализировать (4)")
    parser.add_argument("--chunk-chars", type=int, default=1100, help="размер фрагмента (1100)")
    parser.add_argument("--no-neural", action="store_true", help="без torch: BM25 + эвристика")
    parser.add_argument("--no-web", action="store_true", help="только Википедия, без поиска по интернету")
    parser.add_argument(
        "--no-free-llm",
        action="store_true",
        help="не использовать бесплатную LLM для формулировки ответа",
    )
    parser.add_argument(
        "--llm",
        action="store_true",
        help="ответ через OpenAI-совместимый API (нужен ключ; без ключа бесплатная LLM)",
    )
    parser.add_argument("--model", default=None, help="модель QA/LLM (переопределяет стандартную)")
    parser.add_argument("--embed-model", default=None, help="модель эмбеддингов sentence-transformers")
    parser.add_argument("--context", action="store_true", help="показать найденные фрагменты")
    parser.add_argument("--brief", action="store_true", help="короткий ответ вместо связного текста")
    parser.add_argument("--json", action="store_true", help="машинно-читаемый вывод")
    parser.add_argument("--quiet", action="store_true", help="без служебных сообщений")
    parser.add_argument("--web", action="store_true", help="запустить приложение в браузере")
    parser.add_argument("--host", default="127.0.0.1", help="адрес веб-приложения (127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="порт веб-приложения (8765)")
    parser.add_argument("--no-browser", action="store_true", help="не открывать браузер автоматически")
    parser.add_argument("--no-warmup", action="store_true", help="не загружать модели при старте приложения")
    parser.add_argument(
        "--token",
        nargs="?",
        const="auto",
        default=None,
        help="пароль для веб-доступа; без значения — сгенерировать",
    )
    parser.add_argument(
        "--no-password",
        action="store_true",
        help="открыть веб-доступ без пароля (любой, у кого есть ссылка)",
    )
    parser.add_argument(
        "--tunnel",
        action="store_true",
        help="открыть доступ из интернета через туннель",
    )
    parser.add_argument(
        "--tunnel-provider",
        choices=("auto", "cloudpub", "tuna", "cloudflare"),
        default=os.getenv("VIKA_TUNNEL_PROVIDER", "auto"),
        help="сервис туннеля: auto (сначала CloudPub), cloudpub, tuna или cloudflare",
    )
    parser.add_argument("--no-cache", action="store_true", help="не читать кэш статей")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE), help="папка кэша")
    parser.add_argument("--clear-cache", action="store_true", help="очистить кэш статей и выйти")
    parser.add_argument("--version", action="version", version=f"Вика AI {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _setup_console()
    args = build_parser().parse_args(argv)

    app = WikiNeuro(
        lang=args.lang,
        neural=not args.no_neural,
        max_pages=max(1, args.pages),
        top_k=max(1, args.top_k),
        llm=args.llm,
        chunk_chars=max(300, args.chunk_chars),
        cache_dir=args.cache_dir,
        embed_model=args.embed_model,
        qa_model=args.model,
        use_cache=not args.no_cache,
        full_answer=not args.brief,
        web=not args.no_web,
        free_llm=not args.no_free_llm,
    )

    if args.clear_cache:
        removed = app.client.clear_cache()
        print(f"Удалено файлов из кэша: {removed}")
        return 0

    if args.web:
        from .web import serve

        token = args.token
        if args.no_password:
            token = None
        elif token == "auto":
            token = secrets.token_urlsafe(9)
        elif token is None:
            token = os.getenv("VIKA_TOKEN") or None

        if args.tunnel:
            from .tunnel import start_tunnel

            # Туннель подключается к локальному серверу, наружу порт не открываем.
            if args.host not in ("127.0.0.1", "localhost", "::1"):
                print(f"  · туннель: слушаю только 127.0.0.1 (вместо {args.host})")
            args.host = "127.0.0.1"

        mode = "нейросеть" if app.neural else "лёгкий режим (BM25)"
        sources = "интернет + Википедия" if app.web_search else "Википедия"
        print(f"Вика AI 2.0 (vikaai.ru) · {sources} ({app.lang}) · {mode}")

        # Туннель запускаем только после того, как сервер занял порт.
        on_ready = None
        if args.tunnel:
            on_ready = lambda: start_tunnel(  # noqa: E731
                args.port, token, provider=args.tunnel_provider
            )

        return serve(
            app,
            host=args.host,
            port=args.port,
            open_browser=not args.no_browser and not args.tunnel,
            warmup=not args.no_warmup,
            token=token,
            on_ready=on_ready,
        )


    question = " ".join(args.question).strip()
    if question:
        return ask_once(app, question, args)
    return interactive(app, args)


if __name__ == "__main__":
    raise SystemExit(main())
