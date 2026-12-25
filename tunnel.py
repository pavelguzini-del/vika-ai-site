"""Публичный доступ к Вике через туннель.

Туннель поднимает *исходящее* соединение к сервису туннелей и выдаёт
временную HTTPS-ссылку, которая работает с любого устройства в любом городе.
Порт на роутере открывать не нужно, сервер продолжает слушать 127.0.0.1.

Поддерживаются три провайдера:

* ``cloudpub`` — российский CloudPub (cloudpub.ru): HTTPS без страницы-
  предупреждения, бесплатный тариф (нужен один раз войти / токен);
* ``tuna`` — российский tuna.am: быстрый, но на бесплатном тарифе браузер
  один раз показывает предупреждение (нужен один раз войти);
* ``cloudflare`` — Cloudflare Quick Tunnel (без регистрации, но из России
  часто блокируется провайдером).

По умолчанию (``auto``) выбирается первый, где уже выполнен вход:
CloudPub → Tuna → Cloudflare.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

CLOUDFLARE_URL_RE = re.compile(r"https://[-a-z0-9]+\.trycloudflare\.com")
TUNA_URL_RE = re.compile(r"https://[-a-z0-9]+(?:\.[-a-z0-9]+)*\.tuna\.(?:am|free)")
CLOUDPUB_URL_RE = re.compile(r"https://[-a-z0-9]+\.cloudpub\.ru")

CACHE_DIR = Path.home() / ".cache" / "vika_neuro" / "bin"

# Рядом с пакетом может лежать готовый бинарник (так он и поставляется).
LOCAL_BIN_DIR = Path(__file__).resolve().parent / "bin"

_process: subprocess.Popen | None = None


# ------------------------------------------------------------------ общее
def _binary_name(name: str) -> str:
    return f"{name}.exe" if os.name == "nt" else name


def _hidden_kwargs() -> dict:
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {}


def _find_binary(name: str, env_var: str) -> str | None:
    env = os.getenv(env_var)
    if env and Path(env).is_file():
        return env
    local = LOCAL_BIN_DIR / _binary_name(name)
    if local.is_file():
        return str(local)
    found = shutil.which(name)
    if found:
        return found
    cached = CACHE_DIR / _binary_name(name)
    if cached.is_file():
        return str(cached)
    return None


def _wait_for_port(port: int, host: str = "127.0.0.1", timeout: float = 20.0) -> bool:
    """Ждёт, пока локальный сервер начнёт принимать соединения."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.25)
    return False


def _stop() -> None:
    global _process
    if _process and _process.poll() is None:
        _process.terminate()
        try:
            _process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _process.kill()


def _print_link(base: str, token: str | None, service: str) -> None:
    link = f"{base}/?k={token}" if token else f"{base}/"
    print("\n  · публичная ссылка (откроется из любого города):")
    print(f"      {link}")
    if token:
        print(f"  · пароль: {token}")
    if service == "Tuna":
        print("  · при первом заходе Tuna покажет предупреждение — нажмите")
        print("    «Посетить». Это один раз на каждом устройстве, потом ссылка")
        print("    открывается сразу (пароль из ссылки сохраняется).")
    print(f"  · туннель {service}: живёт, пока запущен этот процесс\n")


def _watch(process: subprocess.Popen, url_re: re.Pattern[str], token: str | None,
           service: str, on_line=None) -> None:
    printed = False
    streams = [s for s in (process.stdout, process.stderr) if s is not None]
    while streams:
        stream = streams[0]
        line = stream.readline()
        if not line:
            streams.pop(0)
            continue
        if on_line:
            on_line(line)
        if printed:
            continue
        match = url_re.search(line)
        if match:
            printed = True
            _print_link(match.group(0), token, service)

    code = process.wait()
    if not printed:
        print(f"\n  ! Туннель {service} завершился (код {code}) и не выдал ссылку.")
        print("    Проверьте интернет и брандмауэр, затем запустите снова.\n")


def _spawn(command: list[str]) -> subprocess.Popen | None:
    try:
        return subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            **_hidden_kwargs(),
        )
    except OSError as exc:
        print(f"\n  ! Не удалось запустить туннель: {exc}\n")
        return None


# --------------------------------------------------------------- Cloudflare
def _download_url() -> str:
    base = "https://github.com/cloudflare/cloudflared/releases/latest/download/"
    if os.name == "nt":
        return base + "cloudflared-windows-amd64.exe"
    if sys.platform.startswith("linux"):
        machine = os.uname().machine.lower()
        if machine in ("aarch64", "arm64"):
            return base + "cloudflared-linux-arm64"
        return base + "cloudflared-linux-amd64"
    raise RuntimeError(
        "Автоскачивание cloudflared поддерживается только для Windows и Linux. "
        "Установите его вручную: https://developers.cloudflare.com/cloudflare-one/"
        "connections/connect-networks/downloads/"
    )


def ensure_cloudflared() -> str:
    """Возвращает путь к cloudflared, при необходимости скачивая его."""
    found = _find_binary("cloudflared", "CLOUDFLARED_PATH")
    if found:
        return found

    target = CACHE_DIR / _binary_name("cloudflared")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print("  · cloudflared не найден — скачиваю (~35 МБ), это один раз…")
    tmp = target.with_name(target.name + ".part")
    try:
        with urllib.request.urlopen(_download_url(), timeout=120) as response:
            with open(tmp, "wb") as out:
                shutil.copyfileobj(response, out)
        tmp.replace(target)
    except Exception as exc:  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Не удалось скачать cloudflared: {exc}") from exc

    if os.name != "nt":
        target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(target)


def _start_cloudflare(port: int, token: str | None) -> None:
    global _process

    try:
        exe = ensure_cloudflared()
    except RuntimeError as exc:
        print(f"\n  ! {exc}\n")
        return

    print("  · подключаюсь к Cloudflare Tunnel…")
    command = [exe, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"]
    process = _spawn(command)
    if process is None:
        return
    _process = process
    atexit.register(_stop)

    def on_line(line: str) -> None:
        if '"level":"error"' in line or " ERR " in line:
            print(f"    cloudflared: {line.strip()[:300]}")

    threading.Thread(
        target=_watch,
        args=(process, CLOUDFLARE_URL_RE, token, "Cloudflare"),
        kwargs={"on_line": on_line},
        name="vika-tunnel",
        daemon=True,
    ).start()


# --------------------------------------------------------------------- Tuna
def _tuna_install_url() -> str:
    if os.name == "nt":
        return "https://releases.tuna.am/tuna/latest/tuna_windows_amd64.zip"
    machine = os.uname().machine.lower()
    arch = "arm64" if machine in ("aarch64", "arm64") else "amd64"
    return f"https://releases.tuna.am/tuna/latest/tuna_linux_{arch}.tar.gz"


def ensure_tuna() -> str:
    """Возвращает путь к tuna, при необходимости скачивая его."""
    found = _find_binary("tuna", "TUNA_PATH")
    if found:
        return found

    target = CACHE_DIR / _binary_name("tuna")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print("  · tuna не найден — скачиваю (~20 МБ), это один раз…")
    url = _tuna_install_url()
    archive = CACHE_DIR / ("tuna_download.zip" if url.endswith(".zip") else "tuna_download.tar.gz")
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            with open(archive, "wb") as out:
                shutil.copyfileobj(response, out)
        if url.endswith(".zip"):
            with zipfile.ZipFile(archive) as bundle:
                member = next(n for n in bundle.namelist() if n.lower().endswith("tuna.exe"))
                with bundle.open(member) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        else:
            with tarfile.open(archive) as bundle:
                member = next(m for m in bundle.getmembers()
                              if m.name.endswith("/tuna") or m.name == "tuna")
                extracted = bundle.extractfile(member)
                assert extracted is not None
                with open(target, "wb") as dst:
                    shutil.copyfileobj(extracted, dst)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Не удалось скачать tuna: {exc}") from exc
    finally:
        archive.unlink(missing_ok=True)

    if os.name != "nt":
        target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(target)


def tuna_free_subdomain(exe: str) -> str | None:
    """Возвращает бесплатный постоянный поддомен аккаунта (если он есть).

    Tuna выдаёт на бесплатном тарифе один постоянный адрес вида
    ``имя.a.tuna.free``. Используем его, чтобы ссылка не менялась.
    Переменная ``TUNA_SUBDOMAIN`` задаёт поддомен вручную.
    """
    env = (os.getenv("TUNA_SUBDOMAIN") or "").strip()
    if env:
        return env
    try:
        result = subprocess.run(
            [exe, "domain", "list"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            **_hidden_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in (result.stdout or "").splitlines():
        match = re.search(r"([-a-z0-9]+)\.a\.tuna\.free\b", line)
        if match:
            return match.group(1)
    return None


def tuna_logged_in(exe: str) -> bool:
    """Проверяет, выполнен ли вход в Tuna (или задан API-ключ)."""
    if os.getenv("TUNA_API_KEY"):
        return True
    try:
        result = subprocess.run(
            [exe, "whoami"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
            **_hidden_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _start_tuna(port: int, token: str | None) -> None:
    global _process

    try:
        exe = ensure_tuna()
    except RuntimeError as exc:
        print(f"\n  ! {exc}\n")
        return

    if not tuna_logged_in(exe):
        print("\n  ! Tuna установлен, но вход не выполнен.")
        print("    Один раз запустите «Войти в Tuna (один раз).bat» или команду:")
        print(f"      \"{exe}\" login")
        print("    Это бесплатно; после входа лаунчер будет работать сразу.\n")
        return

    print("  · подключаюсь к Tuna (tuna.am)…")
    subdomain = tuna_free_subdomain(exe)
    command = [
        exe, "http", str(port),
        "--inspect=false",
        "--no-colors",
        "--log=stdout",
        "--log-format=json",
    ]
    if subdomain:
        command.append(f"--subdomain={subdomain}")
        print(f"    постоянный адрес: https://{subdomain}.a.tuna.free")
    process = _spawn(command)
    if process is None:
        return
    _process = process
    atexit.register(_stop)

    def on_line(line: str) -> None:
        text = line.strip()
        if not text or "tuna.am" in text:
            return
        if '"level":"error"' in text or '"level":"fatal"' in text:
            try:
                message = json.loads(text).get("msg") or text
            except ValueError:
                message = text
            print(f"    tuna: {str(message)[:300]}")

    threading.Thread(
        target=_watch,
        args=(process, TUNA_URL_RE, token, "Tuna"),
        kwargs={"on_line": on_line},
        name="vika-tunnel",
        daemon=True,
    ).start()


# ----------------------------------------------------------------- CloudPub
def _cloudpub_install_url() -> str:
    if os.name == "nt":
        return "https://cloudpub.ru/download/stable/clo-3.7.1043-stable-windows-x86_64.zip"
    machine = os.uname().machine.lower()
    arch = "aarch64" if machine in ("aarch64", "arm64") else "x86_64"
    return f"https://cloudpub.ru/download/stable/clo-3.7.1043-stable-linux-{arch}.tar.gz"


def ensure_cloudpub() -> str:
    """Возвращает путь к clo (CloudPub CLI), при необходимости скачивая его."""
    found = _find_binary("clo", "CLOUDPUB_PATH")
    if found:
        return found

    target = CACHE_DIR / _binary_name("clo")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print("  · clo (CloudPub) не найден — скачиваю (~6 МБ), это один раз…")
    url = _cloudpub_install_url()
    archive = CACHE_DIR / ("clo.zip" if url.endswith(".zip") else "clo.tar.gz")
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            with open(archive, "wb") as out:
                shutil.copyfileobj(response, out)
        if url.endswith(".zip"):
            with zipfile.ZipFile(archive) as bundle:
                member = next(n for n in bundle.namelist() if n.lower().endswith("clo.exe"))
                with bundle.open(member) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        else:
            with tarfile.open(archive) as bundle:
                member = next(m for m in bundle.getmembers()
                              if m.isfile() and os.path.basename(m.name) == "clo")
                extracted = bundle.extractfile(member)
                assert extracted is not None
                with open(target, "wb") as dst:
                    shutil.copyfileobj(extracted, dst)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Не удалось скачать CloudPub: {exc}") from exc
    finally:
        archive.unlink(missing_ok=True)

    if os.name != "nt":
        target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(target)


def cloudpub_logged_in(exe: str) -> bool:
    """Проверяет, что в конфиге CloudPub есть токен."""
    try:
        result = subprocess.run(
            [exe, "options"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            **_hidden_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    for line in (result.stdout or "").splitlines():
        name, _, value = line.partition(":")
        if name.strip() == "token" and value.strip():
            return True
    return False


def _start_cloudpub(port: int, token: str | None) -> None:
    global _process

    try:
        exe = ensure_cloudpub()
    except RuntimeError as exc:
        print(f"\n  ! {exc}\n")
        return

    if not cloudpub_logged_in(exe):
        print("\n  ! CloudPub установлен, но токен не задан.")
        print("    Зарегистрируйтесь на https://cloudpub.ru/dashboard, скопируйте")
        print("    токен из личного кабинета и выполните один раз:")
        print(f"      \"{exe}\" set token ВАШ_ТОКЕН")
        print("    После этого лаунчер будет работать сразу.\n")
        return

    print("  · подключаюсь к CloudPub (cloudpub.ru)…")
    command = [
        exe, "-l", "info", "-v",
        "publish", "http", str(port),
        "--name", "vika-ai",
    ]
    process = _spawn(command)
    if process is None:
        return
    _process = process
    atexit.register(_stop)

    def on_line(line: str) -> None:
        text = line.strip()
        if "Received message: Stop" in text:
            print("    cloudpub: туннель остановлен — вероятно, тот же токен")
            print("    использовался в другом процессе (второй экземпляр).")
        elif text.lower().startswith(("error", "ошибка")):
            print(f"    cloudpub: {text[:300]}")

    threading.Thread(
        target=_watch,
        args=(process, CLOUDPUB_URL_RE, token, "CloudPub"),
        kwargs={"on_line": on_line},
        name="vika-tunnel",
        daemon=True,
    ).start()


# ------------------------------------------------------------------- вход
def start_tunnel(port: int, token: str | None = None, provider: str = "auto") -> None:
    """Запускает туннель в фоне и печатает публичную ссылку, когда она готова.

    ``provider``: ``auto``, ``cloudpub``, ``tuna`` или ``cloudflare``.
    """
    provider = (provider or "auto").lower()

    if not _wait_for_port(port):
        print(f"\n  ! Локальный сервер на 127.0.0.1:{port} не поднялся — туннель не нужен.\n")
        return

    cloudpub_exe = _find_binary("clo", "CLOUDPUB_PATH")
    cloudpub_ready = bool(cloudpub_exe) and cloudpub_logged_in(cloudpub_exe)
    tuna_exe = _find_binary("tuna", "TUNA_PATH")
    tuna_ready = (bool(tuna_exe) and tuna_logged_in(tuna_exe)) or bool(os.getenv("TUNA_API_KEY"))

    if provider == "auto":
        if cloudpub_ready:
            provider = "cloudpub"
        elif tuna_ready:
            provider = "tuna"
        elif cloudpub_exe:
            provider = "cloudpub"  # подскажет, как задать токен
        elif tuna_exe:
            provider = "tuna"      # подскажет, как войти
        else:
            provider = "cloudflare"

    if provider == "cloudpub":
        _start_cloudpub(port, token)
        return

    if provider == "tuna":
        _start_tuna(port, token)
        return

    if provider == "cloudflare":
        _start_cloudflare(port, token)
        return

    print(f"\n  ! Неизвестный провайдер туннеля: {provider}\n")
