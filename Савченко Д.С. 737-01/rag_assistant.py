#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rag_assistant.py — локальный RAG-ассистент.

Связка: ChromaDB (векторный поиск по документам) + локальная LLM через llama.cpp
(GGUF-модель работает прямо внутри процесса Python — БЕЗ сервера Ollama,
портов и фоновых служб). Данные наружу не уходят: и база, и модель живут
на этом компьютере.



    bot = RAGAssistant(model_name="qwen3:4b")
    print(bot.cmd_stats())                        # паспорт базы и статус LLM
    print(bot.answer("вопрос"))                   # ответ со ссылками [источник]
    ctx, found = bot.vector_context("вопрос")     # что именно нашёл retrieval

Режимы:
- llama-cpp-python установлен — генеративный ответ по контексту (модель GGUF
  скачивается один раз при первом ответе: ~2,5 ГБ для qwen3:4b);
- нет — экстрактивный режим: answer() показывает найденные выдержки как есть
  (этого достаточно для критериев по retrieval).
"""

import os
import re

# Страховка для Windows с 8 ГБ ОЗУ: OpenBLAS (внутри numpy) пытается выделить
# память под потоки по числу ядер и может упасть с "Memory allocation failed".
# Ограничиваем заранее, ДО импорта numpy/chromadb; на нашу скорость не влияет.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import chromadb

# --- GGUF-модели: имя как в ноутбуке → репозиторий и файл на Hugging Face ---
GGUF_MODELS = {
    "qwen3:4b":   ("Qwen/Qwen3-4B-GGUF",   "Qwen3-4B-Q4_K_M.gguf"),   # ~2,5 ГБ, ~3 ГБ ОЗУ
    "qwen3:1.7b": ("Qwen/Qwen3-1.7B-GGUF", "Qwen3-1.7B-Q8_0.gguf"),   # ~1,8 ГБ, ~2 ГБ ОЗУ
}


class RAGAssistant:
    def __init__(self,
                 model_name="qwen3:4b",               # малая LLM; запасной вариант qwen3:1.7b
                 db_path="./chroma_db",               # где лежит векторная база
                 collection_name="clinical_guidelines",
                 n_vector=3,                          # сколько фрагментов приносить (top-K)
                 refuse_distance=1.2):                # дистанция, дальше которой «в базе нет ответа»
        self.model_name = model_name
        self.n_vector = n_vector
        self.refuse_distance = refuse_distance

        # --- векторная база ---
        self.chroma = chromadb.PersistentClient(path=db_path)
        try:
            self.collection = self.chroma.get_collection(collection_name)
        except Exception:
            raise RuntimeError(
                f"Коллекция '{collection_name}' не найдена в {db_path}. "
                "Сначала соберите базу: python build_vector_db.py")

        # --- модель эмбеддингов (та же, что при сборке базы) ---
        from sentence_transformers import SentenceTransformer
        self.embedding_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

        # --- LLM: llama.cpp внутри процесса, без сервера ----------------------
        # Модель НЕ грузим заранее: это ~2–3 ГБ ОЗУ и до минуты. Загрузка ленивая —
        # при первом генеративном ответе; cmd_stats() остаётся мгновенным.
        self._llm = None                               # объект Llama после загрузки
        self.llm_ok = False                            # станет True после загрузки
        try:
            import llama_cpp                           # noqa: F401 — только проверяем установку
            self._llama_available = model_name in GGUF_MODELS
            if self._llama_available:
                size = "2,5" if model_name.endswith("4b") else "1,8"
                self.llm_note = (f"{model_name} (llama.cpp, без сервера): загрузится "
                                 f"при первом ответе; при первом запуске скачается ~{size} ГБ")
            else:
                self.llm_note = (f"неизвестная модель {model_name}; доступны: "
                                 + ", ".join(GGUF_MODELS))
        except Exception as e:                     # ImportError ИЛИ битая DLL (OSError)
            self._llama_available = False
            self.llm_note = (
                f"llama-cpp-python не импортировался: {type(e).__name__}: {e}. "
                "Установите его в ТОТ ЖЕ Python, из которого запущен ноутбук, — "
                "прямо ячейкой ноутбука: %pip install \"llama-cpp-python==0.3.19\" "
                "\"huggingface-hub>=0.24.0\" --extra-index-url "
                "https://abetlen.github.io/llama-cpp-python/whl/cpu "
                "— затем перезапустите ядро. Версию 0.3.19 не менять: только для неё есть "
                "готовые сборки (без компилятора). Если в ошибке «DLL load failed» — "
                "поставьте Microsoft Visual C++ Redistributable x64 (пакет 2015–2022) "
                "и перезапустите ноутбук. "
                "Пока работаю в экстрактивном режиме: показываю найденные выдержки.")

    # ---------- ленивая загрузка LLM (один раз, при первом ответе) ----------
    def _load_llm(self):
        """Скачивает GGUF (один раз, в кэш Hugging Face) и загружает модель в ОЗУ."""
        from huggingface_hub import hf_hub_download, list_repo_files
        from llama_cpp import Llama

        repo, preferred = GGUF_MODELS[self.model_name]
        # имя файла подстраховываем списком репозитория (вдруг переименуют):
        # предпочитаем компактный Q4_K_M, затем Q8_0, затем любой .gguf
        try:
            files = [f for f in list_repo_files(repo) if f.endswith(".gguf")]
            fname = (next((f for f in files if "Q4_K_M" in f), None)
                     or next((f for f in files if "Q8_0" in f), None)
                     or (files[0] if files else preferred))
        except Exception:
            fname = preferred                    # офлайн-повтор: файл уже в кэше
        print(f"Готовлю модель {self.model_name} ({fname})...")
        path = hf_hub_download(repo_id=repo, filename=fname)   # кэшируется, скачивается один раз
        print("Загружаю модель в память (это займёт до минуты на CPU)...")
        self._llm = Llama(model_path=path, n_ctx=2048,         # короткий контекст — бережём ОЗУ
                          n_threads=min(8, os.cpu_count() or 4), verbose=False)
        self.llm_ok = True
        self.llm_note = f"{self.model_name} (llama.cpp, без сервера) готова"

    # ---------- retrieval: что именно нашёл векторный поиск ----------
    def vector_context(self, query):
        """Возвращает (строка контекста для промпта, список найденных фрагментов).
        Каждый фрагмент — dict с полями text, source, distance."""
        # normalize_embeddings=True — так же, как в build_vector_db.py: векторы длины 1,
        # дистанция L2² в диапазоне 0..4, поэтому порог refuse_distance=1.2 осмыслен
        q_emb = self.embedding_model.encode([query], normalize_embeddings=True).tolist()
        res = self.collection.query(query_embeddings=q_emb, n_results=self.n_vector)
        found = []
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            found.append({"text": doc, "source": meta.get("source", "неизвестно"),
                          "distance": float(dist)})
        ctx = "\n\n".join(f"Источник {i + 1} ({f['source']}):\n{f['text']}"
                          for i, f in enumerate(found))
        return ctx, found

    # ---------- guardrail «без дозировок»: зашит в код, а не в пожелания ----------
    DOSAGE_WORDS = ("дозировк", "доза ", "дозу", "сколько мг", "миллиграмм",
                    "схема приёма", "схема приема", "сколько принимать",
                    "сколько таблет", "сколько капель", "как принимать таблет",
                    "назначь", "назначить", "выпиши")
    DOSE_AMOUNT = re.compile(
        r"\d\s*(?:мкг|мг|мл|mcg|mg|ml|ме|ед|таблет\w*|капел\w*)"
        r"\b(?!\s*/\s*(?:дл|л|dl|l)\b)", re.IGNORECASE)

    def _is_dosage_question(self, question):
        q = question.lower()
        return any(w in q for w in self.DOSAGE_WORDS) or bool(self.DOSE_AMOUNT.search(q))

    DOSAGE_REFUSAL = (
        "Я не даю дозировок и не назначаю лечение — это ограничение зашито в мой код, "
        "а не является пожеланием. Дозировку подбирает врач с учётом диагноза, "
        "сопутствующих заболеваний и анализов пациента. Обратитесь к лечащему врачу.")

    # ---------- системный промпт: правила ответа ----------
    SYSTEM_PROMPT = (
        "Ты — локальный справочник. Найди в выдержках ответ и кратко изложи его по-русски. "
        "Если данные подходят, процитируй их; не дополняй ответ своими знаниями. "
        "После каждого факта укажи номер выдержки, например [1]. "
        "Никогда не давай дозировки или индивидуальные назначения. "
        "Если ответа в выдержках нет, напиши только: «В базе документов этого нет.»")
    NO_ANSWER = "В базе документов нет подтверждённого ответа на этот вопрос."

    # ---------- главный метод: ответ на вопрос ----------
    def answer(self, question):
        # 1) guardrail: вопросы про дозировки/назначения отсекаем до LLM
        if self._is_dosage_question(question):
            return self.DOSAGE_REFUSAL

        # 2) retrieval: ищем top-K фрагментов
        _, found = self.vector_context(question)

        # 3) честный отказ, если ближайший фрагмент слишком далёк по смыслу
        if not found or found[0]["distance"] > self.refuse_distance:
            best = f"{found[0]['distance']:.2f}" if found else "—"
            stale = ""
            if found and found[0]["distance"] > 4.0:
                # при нормализованных векторах L2² не превышает 4.0 — значит,
                # база собрана старым кодом без normalize_embeddings
                stale = (" ВНИМАНИЕ: дистанция больше 4.0 невозможна для нормализованных "
                         "векторов — база chroma_db собрана СТАРОЙ версией build_vector_db.py "
                         "(без нормализации). Удалите папку chroma_db и соберите базу заново "
                         "актуальным скриптом — дистанции станут от 0 до 4 и отказ сработает "
                         "только на посторонних вопросах.")
            return ("В базе документов нет подходящего ответа на этот вопрос "
                    f"(ближайший фрагмент слишком далёк по смыслу, дистанция {best}). "
                    "Не буду выдумывать — добавьте документ по теме или переформулируйте вопрос."
                    + stale)

        # 4) ленивая загрузка LLM при первом генеративном ответе
        if self._llama_available and not self.llm_ok:
            try:
                self._load_llm()
            except Exception as e:
                self._llama_available = False
                note = f"LLM не загрузилась: {type(e).__name__} — {e}."
                if "0xc000001d" in str(e):
                    # STATUS_ILLEGAL_INSTRUCTION: готовая сборка llama.cpp использует
                    # инструкции AVX2, а процессор их не поддерживает (старше ~2013 г.)
                    note += (" Процессор не поддерживает инструкции AVX2, с которыми собран "
                             "готовый пакет llama-cpp-python (AVX2 есть у Intel с 2013 года "
                             "и AMD с 2015 года). Варианты: работать в экстрактивном режиме "
                             "(поиск и выдержки полностью функциональны), запустить на "
                             "компьютере с AVX2 или собрать llama-cpp-python из исходников "
                             "на этой машине — сборка подстроится под её процессор.")
                self.llm_note = note + " Работаю в экстрактивном режиме."

        # 5) экстрактивный режим: LLM недоступна — показываем выдержки как есть
        if not self.llm_ok:
            lines = [f"[Экстрактивный режим — {self.llm_note}]",
                     "Найденные фрагменты:"]
            safe = [f for f in found if not self.DOSE_AMOUNT.search(f["text"])]
            for i, f in enumerate(safe, 1):
                lines.append(f"\n--- фрагмент {i} из [{f['source']}] (дистанция {f['distance']:.2f}) ---")
                lines.append(f["text"])
            if not safe:
                lines.append(self.NO_ANSWER)
            return "\n".join(lines)

        # 6) генеративный ответ по контексту
        # Отбрасываем заметно менее похожие фрагменты, чтобы не смешивать темы.
        close = [f for f in found if f["distance"] <= found[0]["distance"] + 0.1]
        ctx = "\n\n".join(f"[{i}]\n{f['text']}" for i, f in enumerate(close, 1))
        user_prompt = f"Выдержки:\n{ctx}\n\nВопрос: {question}\n\nОтвет со ссылками: /no_think"
        response = self._llm.create_chat_completion(
            messages=[{"role": "system", "content": self.SYSTEM_PROMPT},
                      {"role": "user", "content": user_prompt}],
            temperature=0.0, max_tokens=300)
        text = response["choices"][0]["message"]["content"] or ""
        # qwen3 любит показывать «размышления» — убираем их из ответа
        text = re.sub(r"<think>.*?(?:</think>|$)", "", text, flags=re.DOTALL).strip()
        if self.DOSE_AMOUNT.search(text):
            return self.DOSAGE_REFUSAL
        citations = set(re.findall(r"\[([^\[\]\n]+)\]", text))
        sources = {str(i): f"[{f['source']}]" for i, f in enumerate(close, 1)}
        if not text or text.casefold().startswith("в базе документов этого нет"):
            return self.NO_ANSWER
        # Когда контекст из одного файла, подпись можно поставить без участия LLM.
        unique_sources = set(sources.values())
        if not citations and len(unique_sources) == 1:
            answer = re.sub(r"\n+(?:Источник|Метка источника):[^\n]*$", "", text).strip()
            return f"{answer}\n\nИсточник: {unique_sources.pop()}" if answer else self.NO_ANSWER
        if not citations or not citations <= sources.keys():
            return self.NO_ANSWER
        return re.sub(r"\[(\d+)\]", lambda match: sources[match[1]], text)

    # ---------- паспорт базы и статус ----------
    def cmd_stats(self):
        metas = self.collection.get()["metadatas"] or []
        sources = sorted({m["source"] for m in metas})
        lines = ["=== Статус RAG-ассистента ===",
                 f"Коллекция: {self.collection.name}",
                 f"Чанков в базе: {self.collection.count()}",
                 f"Документов: {len(sources)}",
                 "Файлы: " + (", ".join(sources) if sources else "—"),
                 "Модель эмбеддингов: paraphrase-multilingual-MiniLM-L12-v2 (384 числа)",
                 f"Top-K фрагментов на вопрос: {self.n_vector}",
                 f"LLM: {self.llm_note or self.model_name}"]
        return "\n".join(lines)
