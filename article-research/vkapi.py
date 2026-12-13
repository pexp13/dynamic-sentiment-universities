"""Минимальный клиент VK API: ключи из .env, вызов метода с паузой под лимит."""
import json
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

API_URL = "https://api.vk.com/method/"
API_VERSION = "5.199"
HERE = Path(__file__).parent
MIN_INTERVAL = 0.35  # лимит ~3 запроса в секунду на ключ, общий для всех потоков

_rate_lock = threading.Lock()
_next_slot = 0.0


def _wait_slot():
    """Запросы из разных потоков стартуют не чаще раза в MIN_INTERVAL."""
    global _next_slot
    with _rate_lock:
        now = time.monotonic()
        start = max(now, _next_slot)
        _next_slot = start + MIN_INTERVAL
    time.sleep(max(0.0, start - now))


class VKError(RuntimeError):
    def __init__(self, method, code, msg):
        super().__init__(f"{method}: ошибка {code}: {msg}")
        self.code = code


def load_env(path=HERE / ".env"):
    env = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip()
    return env


def call(method, token, **params):
    params.update(access_token=token, v=API_VERSION)
    data = urllib.parse.urlencode(params).encode("utf-8")
    for attempt in range(3):
        _wait_slot()
        with urllib.request.urlopen(API_URL + method, data=data, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        if "error" not in body:
            return body["response"]
        err = body["error"]
        if err.get("error_code") == 6:  # слишком много запросов в секунду — подождать и повторить
            time.sleep(1 + attempt)
            continue
        raise VKError(method, err.get("error_code"), err.get("error_msg"))
    raise VKError(method, 6, "Too many requests per second")
