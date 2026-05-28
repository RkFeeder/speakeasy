from __future__ import annotations


def _distance(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for row, left in enumerate(reference, start=1):
        current = [row]
        for column, right in enumerate(hypothesis, start=1):
            current.append(min(current[-1] + 1, previous[column] + 1, previous[column - 1] + (left != right)))
        previous = current
    return previous[-1]


def _rate(references: list[list[str]], hypotheses: list[list[str]]) -> float:
    edits = sum(_distance(reference, hypothesis) for reference, hypothesis in zip(references, hypotheses))
    units = sum(len(reference) for reference in references)
    return float(edits / units) if units else 0.0


def evaluate_texts(references: list[str], hypotheses: list[str]) -> dict[str, float]:
    character_references = [list(text.replace(" ", "")) for text in references]
    character_hypotheses = [list(text.replace(" ", "")) for text in hypotheses]
    word_references = [text.split() for text in references]
    word_hypotheses = [text.split() for text in hypotheses]
    return {"cer": _rate(character_references, character_hypotheses), "wer": _rate(word_references, word_hypotheses)}
