"""InfoExpert: последовательная загрузка справки с проверкой локальных копий."""
from datetime import datetime, timezone
from pathlib import Path
from urllib.robotparser import RobotFileParser
import json
import random
import re
import time

import requests
from bs4 import BeautifulSoup

HOST = "https://инфо-предприятие.рф"
BASE = HOST + "/help/platform/"
AGENT = "InfoExpert/1.0"


def inspect_article(raw):
    """Проверяем содержимое, не меняя исходные байты."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1251")
    if "</html>" not in text.lower():
        raise ValueError("Неполный HTML")
    soup = BeautifulSoup(text, "lxml")
    block = soup.select_one("#innerdiv")
    if not soup.title or not block or not block.get_text(strip=True):
        raise ValueError("Нет заголовка или содержимого статьи")
    return soup.title.get_text(" ", strip=True).split(">")[-1].strip()


def load_rules(session):
    response = session.get(HOST + "/robots.txt", timeout=(8, 25), allow_redirects=False)
    if response.status_code != 200:
        raise RuntimeError(f"robots.txt: HTTP {response.status_code}")
    text = response.content.decode("utf-8-sig", errors="replace")
    if not re.search(r"(?im)^\s*user-agent\s*:", text):
        raise ValueError("Не удалось распознать robots.txt")
    rules = RobotFileParser()
    rules.parse(text.splitlines())
    return rules


def collect(rows, root, pause=3, attempts=2):
    """Один поток. Повторяем только временные сбои, максимум один раз."""
    if attempts not in (1, 2):
        raise ValueError("Разрешены одна или две попытки на страницу")
    raw_dir = Path(root) / "data" / "raw"
    log = Path(root) / "logs" / "collection.jsonl"
    raw_dir.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    results, rules = [], None
    failures = sent = 0

    with requests.Session() as session:
        session.headers.update({"User-Agent": AGENT})
        for row in rows:
            name, url = row["Страница"], row["URL"]
            if not re.fullmatch(r"[a-zA-Z0-9_-]+\.html?", name) or url != BASE + name:
                raise ValueError(f"Некорректный адрес: {url}")
            target = raw_dir / name
            result = {"Страница": name, "URL": url, "Статус": "ошибка",
                      "Байт": 0, "Заголовок": "", "Попыток": 0, "Ошибка": ""}
            stop = False
            if target.is_file():
                try:
                    raw = target.read_bytes()
                    title = inspect_article(raw)
                    result.update({"Статус": "на диске", "Заголовок": title, "Байт": len(raw)})
                except ValueError:
                    pass  # Повреждённую копию заменяем после успешной проверки.

            if result["Статус"] != "на диске" and rules is None:
                try:
                    rules = load_rules(session)
                    pause = max(3, pause, rules.crawl_delay(AGENT) or 0)
                    rate = rules.request_rate(AGENT)
                    if rate and rate.requests > 0:
                        pause = max(pause, rate.seconds / rate.requests)
                    print(f"robots.txt проверен. Минимальная пауза {pause:g} с.")
                except (requests.RequestException, RuntimeError, ValueError) as exc:
                    result["Ошибка"] = f"Не удалось проверить robots.txt. Сбор остановлен. {exc}"
                    stop = True

            if not stop and result["Статус"] != "на диске":
                if not rules.can_fetch(AGENT, url):
                    result["Статус"] = "исключено robots.txt"
                else:
                    for attempt in range(1, attempts + 1):
                        if sent and sent % 50 == 0:
                            print("Дополнительная пауза 30 с.")
                            time.sleep(30)
                        time.sleep(max(pause, random.uniform(3, 5)) * attempt)
                        sent += 1
                        result["Попыток"] = attempt
                        retry = False
                        try:
                            response = session.get(url, timeout=(8, 25), allow_redirects=False)
                            status = response.status_code
                            if status == 200:
                                raw = response.content
                                title = inspect_article(raw)
                                tmp = target.with_suffix(target.suffix + ".part")
                                tmp.write_bytes(raw)
                                tmp.replace(target)
                                result.update({"Статус": "загружено", "Заголовок": title,
                                               "Байт": len(raw), "Ошибка": ""})
                                failures = 0
                                break
                            result["Ошибка"] = f"HTTP {status}"
                            if status in (401, 403, 429) or "Retry-After" in response.headers:
                                stop = True
                                result["Ошибка"] += ". Сбор остановлен."
                                if "Retry-After" in response.headers:
                                    result["Ошибка"] += " Retry-After: " + response.headers["Retry-After"]
                            retry = status in (408, 500, 502, 503, 504)
                        except requests.RequestException as exc:
                            result["Ошибка"] = str(exc)
                            retry = isinstance(exc, (requests.Timeout, requests.ConnectionError))
                        except ValueError as exc:
                            result["Ошибка"] = str(exc)
                        failures += 1
                        if failures >= 3:
                            stop = True
                            result["Ошибка"] += " Остановка после трёх неудачных запросов подряд."
                        if stop or not retry:
                            break

            result["Время UTC"] = datetime.now(timezone.utc).isoformat()
            with log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(result, ensure_ascii=False) + "\n")
            results.append(result)
            print(f"{len(results):>3}  {name}  {result['Статус']}  {result['Ошибка']}", flush=True)
            if stop:
                break
    return results
