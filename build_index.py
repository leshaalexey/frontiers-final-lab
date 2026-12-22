"""Сохраняет векторы фрагментов рядом с исходным текстом."""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


def connect(url_field="LLM_BASE_URL"):
    load_dotenv(Path(".env"))
    base_url = os.getenv(url_field) or os.environ["LLM_BASE_URL"]
    return OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=base_url)


def embed(client, texts):
    response = client.embeddings.create(
        model=os.environ["EMBEDDING_MODEL"],
        input=texts,
        encoding_format="float",
    )
    # index — позиция текста во входном списке.
    ordered = sorted(response.data, key=lambda item: item.index)
    return [item.embedding for item in ordered]


def main():
    client = connect("EMBEDDING_BASE_URL")
    records = json.loads(Path("corpus.json").read_text(encoding="utf-8"))
    document_prefix = os.getenv("DOCUMENT_PREFIX", "")
    texts = [document_prefix + record["text"] for record in records]
    vectors = embed(client, texts)
    for record, vector in zip(records, vectors, strict=True):
        record["embedding"] = vector

    dimensions = {len(record["embedding"]) for record in records}
    if len(dimensions) != 1 or 0 in dimensions:
        raise ValueError("Векторы должны быть непустыми и одинаковой размерности.")
    with open("index.json", "w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=2)
    print(f"Записей в индексе — {len(records)}. Размерность — {len(vectors[0])}.")


if __name__ == "__main__":
    main()
