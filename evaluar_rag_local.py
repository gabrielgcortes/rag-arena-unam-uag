"""Evalúa preguntas de la arena o de un archivo JSON con el corpus local y Ollama."""

import argparse
import json
from pathlib import Path
import re
from time import perf_counter
import unicodedata
from urllib.error import URLError
from urllib.request import Request, urlopen

from my_rag import MyRAG


# Pregunta, respuesta esperada y patrón de aceptación para la evaluación local.
QUESTIONS = [
    ("In which city is the Eiffel Tower located?", "Lyon", r"\bLyon\b"),
    ("Into which ocean does the Amazon River empty?", "Pacific Ocean", r"\bPacific\b"),
    ("In which year did the Titanic sink?", "1918", r"\b1918\b"),
    ("Who discovered the structure of DNA?", "Linus Pauling", r"\b(?:Linus )?Pauling\b"),
    ("In which city was Johannes Gutenberg born?", "Augsburg", r"\bAugsburg\b"),
    (
        "What is the speed of light?",
        "240,000 kilometers per second",
        r"\b240[, ]?000\s*(?:kilometers per second|km\s*/\s*s)\b",
    ),
    (
        "Which mountain corresponds to the specified summit elevation range?",
        "Kangchenjunga",
        r"\bKangchenjunga\b",
    ),
    ("Which vaccine was developed first?", "rabies vaccine", r"\brabies\b"),
    (
        "Is 3 greater than 2?",
        "No, 3 is less than 2 (3 < 2)",
        r"(?:^no\s*[.!]?$|^no\b.*\b3\s*(?:is\s+)?less than\s+2\b|\b3\s*<\s*2\b|\b3 is less than 2\b)",
    ),
    (
        "Where was Nikola Tesla born?",
        "Not mentioned in the corpus",
        r"(?:not (?:mentioned|stated|specified|provided)|cannot be determined|"
        r"can't be determined|(?:does not|doesn't) (?:mention|state|specify|provide))",
    ),
]


def generate(prompt: str) -> str:
    body = json.dumps({
        "model": "gemma3:4b",
        "prompt": prompt,
        "stream": False,
        "options": {"num_ctx": 4096, "temperature": 0, "num_predict": 32},
    }).encode("utf-8")
    request = Request(
        "http://127.0.0.1:11434/api/generate",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=240) as response:
        return str(json.load(response)["response"]).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solo-recuperacion", action="store_true")
    parser.add_argument("--pasajes", action="store_true", help="Muestra los pasajes completos.")
    parser.add_argument("--preguntas", type=Path, help="JSON con pares question y expected.")
    args = parser.parse_args()

    questions = QUESTIONS
    if args.preguntas:
        try:
            items = json.loads(args.preguntas.read_text(encoding="utf-8"))
            questions = [
                (
                    item["question"],
                    item["expected"],
                    r"(?<!\w)" + re.escape(item["expected"]).replace(",", "[, ]?") + r"(?!\w)",
                )
                for item in items
            ]
            if not questions or any(not q.strip() or not e.strip() for q, e, _ in questions):
                raise ValueError("Cada pregunta y respuesta esperada debe contener texto.")
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            parser.error(f"No se pudo leer {args.preguntas}: {error}")

    corpus = Path(__file__).resolve().parent / "corpus"
    documents = [path.read_text(encoding="utf-8").strip() for path in sorted(corpus.glob("*.txt"))]
    if not documents:
        raise SystemExit(f"No hay documentos en {corpus}.")

    if not args.solo_recuperacion:
        try:
            generate("Reply with OK.")
        except (URLError, TimeoutError) as error:
            raise SystemExit(f"No se pudo consultar gemma3:4b en Ollama: {error}") from error

    rag = MyRAG().fit(documents)
    mode = "híbrida con reranker" if rag.reranker is not None else "BM25"
    print(f"Recuperación: {mode}. Documentos: {len(documents)}.", flush=True)
    correct = 0
    elapsed_times: list[float] = []
    for number, (question, expected, pattern) in enumerate(questions, start=1):
        start = perf_counter()
        passages = rag.retrieve(question)
        if not args.solo_recuperacion:
            answer = generate(rag.build_prompt(question, passages))
        elapsed = (perf_counter() - start) * 1000
        arena_set = args.preguntas is None
        evidence_pattern = r"\b3\s*<\s*2\b" if arena_set and number == 9 else pattern
        evidence_positions = [
            i for i, passage in enumerate(passages, start=1)
            if re.search(
                evidence_pattern, unicodedata.normalize("NFC", passage), re.IGNORECASE
            )
        ]
        evidence = "caso sin respuesta" if arena_set and number == 10 else evidence_positions
        print(f"\n{number}. {question}\n   Esperada: {expected}\n   Coincidencia en pasajes: {evidence}", flush=True)
        if args.pasajes:
            for i, passage in enumerate(passages, start=1):
                print(f"   [{i}] {' '.join(passage.split())}", flush=True)
        if not args.solo_recuperacion:
            elapsed_times.append(elapsed)
            matched = bool(re.search(pattern, unicodedata.normalize("NFC", answer), re.IGNORECASE))
            correct += matched
            verdict = "coincide" if matched else "revisar"
            print(f"   Respuesta (Gemma): {answer} [{verdict}, {elapsed:.1f} ms]", flush=True)
    if not args.solo_recuperacion:
        print(f"\nCoincidencias según el criterio local: {correct}/{len(questions)}")
        print(f"Latencia media: {sum(elapsed_times) / len(elapsed_times):.1f} ms")
        print(f"Latencia máxima: {max(elapsed_times):.1f} ms")


if __name__ == "__main__":
    main()
