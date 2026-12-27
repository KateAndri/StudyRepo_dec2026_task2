# -*- coding: utf-8 -*-
"""
Запуск локального RAG-ассистента из терминала:
    python спросить_бота.py
    python спросить_бота.py "Когда ждать пиковых недель нагрузки?"
"""

import sys
from rag_assistant import RAGAssistant


def main():
    bot = RAGAssistant(model_name="qwen3:4b")  # если мало ОЗУ: "qwen3:1.7b"

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        print(bot.answer(question))
        return

    print(bot.cmd_stats())
    print("\nЛокальный RAG-ассистент. Введите вопрос (пустая строка или exit — выход):")

    while True:
        try:
            q = input("\nВопрос> ").strip()
        except EOFError:
            break
        if not q or q.lower() in ("exit", "quit", "выход"):
            break
        print("\n" + bot.answer(q))


if __name__ == "__main__":
    main()