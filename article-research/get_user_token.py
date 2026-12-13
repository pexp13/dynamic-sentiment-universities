"""Получение пользовательского ключа через VK ID (OAuth 2.1 + PKCE) и проверка комментариев.

1. В .env заполнить VK_APP_ID (ID приложения) и VK_REDIRECT_URI (доверенный redirect URL
   из настроек приложения, например http://localhost).
2. python get_user_token.py
3. Скрипт откроет браузер: войти в ВК и разрешить доступ.
4. Браузер уйдёт на redirect URL (страница может не открыться — это нормально).
   Скопировать ВЕСЬ адрес из адресной строки и вставить в консоль.
5. Скрипт обменяет код на ключ, сохранит его в .env (VK_USER_TOKEN) и проверит wall.getComments.

Ключ в консоль не печатается.
"""
import base64
import hashlib
import json
import re
import secrets
import sys
import urllib.parse
import urllib.request
import webbrowser

from vkapi import HERE, VKError, call, load_env

AUTH_URL = "https://id.vk.com/authorize"
TOKEN_URL = "https://id.vk.com/oauth2/auth"
SCOPE = "wall groups"
TEST_DOMAIN = "udotgang"


def pkce_pair():
    verifier = secrets.token_urlsafe(64)[:96]
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    return verifier, challenge


def save_env_value(key, value):
    path = HERE / ".env"
    text = path.read_text(encoding="utf-8")
    line = f"{key}={value}"
    if re.search(rf"^{key}=.*$", text, flags=re.M):
        text = re.sub(rf"^{key}=.*$", lambda _: line, text, flags=re.M)
    else:
        text = text.rstrip("\n") + f"\n{line}\n"
    path.write_text(text, encoding="utf-8")


def main():
    env = load_env()
    app_id, redirect = env.get("VK_APP_ID"), env.get("VK_REDIRECT_URI")
    if not app_id or not redirect:
        sys.exit("В .env заполните VK_APP_ID и VK_REDIRECT_URI")

    verifier, challenge = pkce_pair()
    state = secrets.token_urlsafe(24)
    url = AUTH_URL + "?" + urllib.parse.urlencode({
        "response_type": "code", "client_id": app_id, "redirect_uri": redirect,
        "code_challenge": challenge, "code_challenge_method": "S256",
        "state": state, "scope": SCOPE,
    })
    print("Открываю браузер. Если не открылся, перейдите по ссылке вручную:\n" + url + "\n")
    webbrowser.open(url)

    back = input("Вставьте сюда полный адрес, на который вас перенаправило: ").strip()
    params = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(back).query))
    if "error" in params:
        sys.exit(f"VK ID вернул ошибку: {params.get('error')}: {params.get('error_description', '')}")
    # VK ID иногда кладёт всё в параметр payload в виде JSON
    if "payload" in params:
        params.update(json.loads(params["payload"]))
    if params.get("state") != state:
        sys.exit("state не совпал — начните заново")
    code, device_id = params.get("code"), params.get("device_id")
    if not code or not device_id:
        sys.exit(f"В адресе нет code/device_id. Получены параметры: {sorted(params)}")

    data = urllib.parse.urlencode({
        "grant_type": "authorization_code", "code": code, "code_verifier": verifier,
        "client_id": app_id, "device_id": device_id, "redirect_uri": redirect, "state": state,
    }).encode()
    with urllib.request.urlopen(TOKEN_URL, data=data, timeout=30) as resp:
        token_resp = json.loads(resp.read().decode("utf-8"))
    if "access_token" not in token_resp:
        sys.exit(f"Обмен кода не удался: {token_resp.get('error')}: {token_resp.get('error_description', '')}")

    save_env_value("VK_USER_TOKEN", token_resp["access_token"])
    if token_resp.get("refresh_token"):
        save_env_value("VK_USER_REFRESH_TOKEN", token_resp["refresh_token"])
        save_env_value("VK_DEVICE_ID", device_id)
    print(f"Ключ сохранён в .env. Выданные права: {token_resp.get('scope', '?')}, "
          f"срок жизни: {token_resp.get('expires_in', '?')} с")

    # проверка: комментарии к первому посту с комментариями
    token = token_resp["access_token"]
    wall = call("wall.get", token, domain=TEST_DOMAIN, count=20)
    post = next((p for p in wall["items"] if p.get("comments", {}).get("count")), None)
    if not post:
        sys.exit("Не нашёл поста с комментариями для проверки")
    try:
        comments = call("wall.getComments", token, owner_id=post["owner_id"], post_id=post["id"], count=5)
        print(f"wall.getComments РАБОТАЕТ: получено {len(comments['items'])} комментариев")
    except VKError as e:
        print(f"wall.getComments не работает и с этим ключом: {e}")


if __name__ == "__main__":
    main()
