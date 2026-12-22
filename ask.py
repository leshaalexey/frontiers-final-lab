import json
import os
from pathlib import Path

import numpy as np
from openai import APITimeoutError

from build_index import connect, embed


INSTRUCTION = (
    "Отвечай кратко по-русски. Если в запросе есть раздел «Фрагменты», используй его. "
    "Можно объединять сведения из нескольких фрагментов, если из них следует ответ. "
    "Обоснуй вывод ссылками на идентификаторы в квадратных скобках. "
    "Если вывод сделать нельзя, скажи, каких сведений не хватает. "
    "Если раздела «Фрагменты» нет, сразу отвечай по своим знаниям."
)


def answer(client, prompt):
    try:
        result = client.responses.create(
            model=os.environ["LLM_MODEL"],
            instructions=INSTRUCTION,
            input=prompt,
            reasoning={"effort": "none"},
            max_output_tokens=500,
        )
    except APITimeoutError:
        return "Учебный сервер не успел ответить."

    text = result.output_text.strip()
    if result.status == "incomplete":
        reason = getattr(result.incomplete_details, "reason", None)
        note = "Модель исчерпала лимит токенов." if reason == "max_output_tokens" else "Ответ оборвался."
        return f"{text}\n{note}".strip()
    return text or f"Сервер вернул ответ без текста (статус {result.status})."


def cosine_similarity(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("Нужны одномерные векторы одинаковой длины")
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        raise ValueError("Сходство с нулевым вектором не определено")
    return float(np.dot(a, b) / (norm_a * norm_b))


def main():
    records = json.loads(Path("index.json").read_text(encoding="utf-8"))
    question = input("Вопрос: ").strip()
    embedding_client = connect("EMBEDDING_BASE_URL")
    llm_client = connect()
    query_prefix = os.getenv("QUERY_PREFIX", "")
    query_vector, = embed(embedding_client, [query_prefix + question])

    matches = [(cosine_similarity(query_vector, record["embedding"]), record) for record in records]
    matches.sort(key=lambda match: match[0], reverse=True)
    fragments = []
    for score, record in matches[:3]:
        print(f"\n{record['id']} · {score:.3f}\n{record['source']}\n{record['text']}")
        fragments.append(f"[{record['id']}]\n{record['text']}")

    prompt = f"Вопрос: {question}\n\nФрагменты:\n" + "\n\n".join(fragments)
    print(f"\nЗапрос с RAG\n{prompt}")
    # Одна модель и инструкция, два независимых запроса.
    print(f"\nС RAG\n{answer(llm_client, prompt)}")
    print(f"\nБез RAG\n{answer(llm_client, question)}")


if __name__ == "__main__":
    main()
