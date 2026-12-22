import os
import json
import requests

# Настройки программы. По умолчанию используется безопасная имитация.
REAL = os.getenv("REAL_LLM") == "1"
MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:0.5b")
API_URL = "http://127.0.0.1:11434/api/chat"


def ask(messages, temperature=0.2):
    """Отправляет историю в Ollama или возвращает ответ-имитацию."""
    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_p": 0.9
        }
    }

    if not REAL:
        question = messages[-1]["content"]
        return {
            "message": {"content": "[ИМИТАЦИЯ] " + question},
            "mode": "mock"
        }

    response = requests.post(API_URL, json=payload, timeout=90)
    response.raise_for_status()
    return response.json()


def save_history(history):
    """Сохраняет историю диалога в JSON."""
    result = {
        "mode": "real" if REAL else "mock",
        "model": MODEL if REAL else None,
        "messages": history
    }
    with open("dialog.json", "w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)


def get_answer(history, temperature=0.2):
    """Получает текст ответа и проверяет формат ответа сервера."""
    data = ask(history, temperature)
    answer = data["message"]["content"]
    if not isinstance(answer, str):
        raise ValueError("Ответ сервера имеет неправильный формат")
    return answer


def main():
    print("Лабораторная работа №26. Языковые модели: API и диалог")
    print("Режим:", "REAL (Ollama)" if REAL else "MOCK (имитация)")

    # Шаг 1. Создаём историю и проверяем запрос к API.
    history = [{"role": "system", "content": "Отвечай кратко."}]
    questions = ["Как сохранить игру?", "А как загрузить её?"]

    print("\n=== Шаг 1. Диалог с историей ===")
    for question in questions:
        history.append({"role": "user", "content": question})
        try:
            answer = get_answer(history)
            print("Ответ:", answer)
            history.append({"role": "assistant", "content": answer})
        except (requests.RequestException, KeyError, ValueError, TypeError) as error:
            history.pop()
            print("Ошибка API:", type(error).__name__)
            break

    save_history(history)
    print("Сообщений в истории:", len(history))
    print("История сохранена в dialog.json")

    # Самостоятельное задание 1. Добавляем третий вопрос.
    print("\n=== Самостоятельное задание 1. Три вопроса ===")
    if len(history) == 5:
        history.append({"role": "user", "content": "Как сделать резервную копию?"})
        try:
            answer = get_answer(history)
            print("Ответ:", answer)
            history.append({"role": "assistant", "content": answer})
        except (requests.RequestException, KeyError, ValueError, TypeError) as error:
            history.pop()
            print("Ошибка API:", type(error).__name__)
    save_history(history)
    print("Количество сообщений:", len(history))
    print("Ожидаемый результат в mock при успехе: 7 сообщений.")

    # Самостоятельное задание 2. Проверяем обработку ошибки.
    # Запрос отправляется на закрытый локальный порт, настройки системы не меняются.
    print("\n=== Самостоятельное задание 2. Обработка сбоя ===")
    test_messages = [{"role": "user", "content": "Проверка соединения"}]
    try:
        requests.post("http://127.0.0.1:1/api/chat", json={"messages": test_messages}, timeout=2)
        print("На тестовом адресе получен ответ.")
    except requests.RequestException as error:
        print("Сбой обработан без traceback:", type(error).__name__)
    print("Основной адрес API не изменялся.")

    # Самостоятельное задание 3. Сравниваем параметры генерации.
    print("\n=== Самостоятельное задание 3. Параметры ===")
    question = [{"role": "user", "content": "Назови два способа учить Python."}]
    for temperature in [0.2, 0.8]:
        try:
            answer = get_answer(question, temperature)
            print("temperature", temperature, ":", answer)
        except (requests.RequestException, KeyError, ValueError, TypeError) as error:
            print("Нет корректного ответа сервера:", type(error).__name__)
            break

    # Мини-челлендж. Проверяем неоднозначную просьбу без контекста.
    print("\n=== Мини-челлендж ===")
    edge_question = [{
        "role": "user",
        "content": "Сделай это лучше."
    }]
    print("До запуска: ожидаю, что модель попросит уточнить, что именно нужно улучшить.")
    try:
        answer = get_answer(edge_question)
        print("Ответ на пограничный вопрос:", answer)
        print("В mock вернулась имитация, а не ответ настоящей LLM.")
    except (requests.RequestException, KeyError, ValueError, TypeError) as error:
        print("Запрос не выполнен:", type(error).__name__)

    print("\nВывод:")
    print("Программа показывает отправку JSON, хранение истории и обработку ошибок.")
    if REAL:
        print("Использовалась локальная модель Ollama:", MODEL)
    else:
        print("Выполнен режим mock. Настоящая языковая модель не вызывалась.")


if __name__ == "__main__":
    main()
