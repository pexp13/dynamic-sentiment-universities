"""Проверка доступа к VK API: тянет последние посты и комментарии паблика.

Запуск:  python vk_test.py [короткое_имя_паблика]
Ключи берутся из .env рядом со скриптом (VK_SERVICE_TOKEN, VK_USER_TOKEN).
"""
import sys
from datetime import datetime

from vkapi import VKError, call, load_env

DEFAULT_DOMAIN = "udotgang"


def main():
    domain = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DOMAIN
    env = load_env()
    token = env.get("VK_SERVICE_TOKEN")
    if not token:
        sys.exit("В .env не заполнен VK_SERVICE_TOKEN")
    # комментарии отдаются только по пользовательскому ключу
    user_token = env.get("VK_USER_TOKEN") or token

    group = call("groups.getById", token, group_id=domain, fields="members_count,city")
    group = group["groups"][0] if isinstance(group, dict) else group[0]
    print(f"Паблик: {group['name']} (id {group['id']})")
    print(f"Подписчиков: {group.get('members_count', '?')}, город: {group.get('city', {}).get('title', '—')}")

    wall = call("wall.get", token, domain=domain, count=5)
    print(f"Постов на стене: {wall['count']}\n")
    comments_ok = True

    for post in wall["items"]:
        date = datetime.fromtimestamp(post["date"]).strftime("%Y-%m-%d %H:%M")
        text = post["text"].replace("\n", " ")[:120] or "(без текста)"
        n_comments = post.get("comments", {}).get("count", 0)
        print(f"[{date}] комментариев: {n_comments}\n  {text}")

        if n_comments and comments_ok:
            try:
                comments = call("wall.getComments", user_token, owner_id=post["owner_id"],
                                post_id=post["id"], count=3, sort="asc")
            except VKError as e:
                # сервисный ключ не даёт читать комментарии (ошибка 1051), нужен пользовательский
                print(f"    ! комментарии недоступны: {e}")
                comments_ok = False
                continue
            for c in comments["items"]:
                c_text = c.get("text", "").replace("\n", " ")[:100]
                if c_text:
                    print(f"    > {c_text}")
        print()

    print("Посты: доступ работает.")
    print("Комментарии: " + ("доступ работает." if comments_ok else "НЕТ доступа с этим ключом."))


if __name__ == "__main__":
    main()
