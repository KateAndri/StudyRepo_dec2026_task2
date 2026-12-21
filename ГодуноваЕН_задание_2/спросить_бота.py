# -*- coding: utf-8 -*-
"""
Точка входа для запуска RAG-ассистента из VS Code или командной строки.

Перед первым запуском один раз соберите векторную базу:
    python build_vector_db.py

Диалог с ботом:
    python спросить_бота.py

Один вопрос — один ответ (удобно для проверок):
    python спросить_бота.py "Когда ждать пиковых недель нагрузки?"
"""
import os
# Страховка для Windows с 8 ГБ ОЗУ: без этого OpenBLAS иногда падает
# с "Memory allocation failed" уже на импорте numpy
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
from rag_assistant import RAGAssistant


def main():
    bot = RAGAssistant()          # qwen3:4b; если 8 ГБ ОЗУ тесно — RAGAssistant(model_name="qwen3:1.7b")
    print(bot.cmd_stats())

    # режим одного вопроса: python спросить_бота.py "вопрос"
    if len(sys.argv) > 1:
        q = " ".join(sys.argv[1:])
        print("\nВопрос:", q, "\n")
        print(bot.answer(q))
        return

    # диалоговый режим
    print("\nЗадавайте вопросы (пустая строка или Ctrl+C — выход).")
    while True:
        try:
            q = input("\nВопрос: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            break
        print("\n" + bot.answer(q))


if __name__ == "__main__":
    main()
