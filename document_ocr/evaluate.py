"""Score Devanagari document transcriptions without page-specific corrections."""
import argparse
import json
import unicodedata
from pathlib import Path


def normalize(text, lexical=False):
    text = unicodedata.normalize("NFC", text)
    if lexical:
        text = "".join(" " if unicodedata.category(c).startswith("P") else c
                       for c in text if c not in "\u200c\u200d")
    return " ".join(text.split())


def distance(a, b, trace=False):
    """Levenshtein distance with optional backtracking for word-level errors."""
    prev = list(range(len(b)+1))
    table = [prev] if trace else None
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j]+1, row[-1]+1, prev[j-1]+(x != y)))
        if trace:
            table.append(row)
        prev = row
    if not trace:
        return prev[-1]
    i, j = len(a), len(b)
    edits = []
    while i or j:
        if i and j and a[i-1] == b[j-1]:
            i, j = i-1, j-1
        elif i and j and table[i][j] == table[i-1][j-1]+1:
            edits.append(dict(operation="replace", reference=a[i-1], prediction=b[j-1], position=i))
            i, j = i-1, j-1
        elif i and table[i][j] == table[i-1][j]+1:
            edits.append(dict(operation="delete", reference=a[i-1], prediction="", position=i))
            i -= 1
        else:
            edits.append(dict(operation="insert", reference="", prediction=b[j-1], after=i))
            j -= 1
    return edits[::-1]


def score(reference, prediction, lexical=False):
    a, b = (normalize(t, lexical) for t in (reference, prediction))
    if not a:
        raise ValueError("Reference must contain text after normalization.")
    chars = distance(a, b)
    words = distance(a.split(), b.split(), trace=True)
    return dict(reference_codepoints=len(a), character_edits=chars, cer=chars/len(a),
                reference_tokens=len(a.split()), predicted_tokens=len(b.split()),
                word_edits=len(words), wer=len(words)/len(a.split()), differences=words)


def evaluate(reference, prediction):
    return {name: score(reference, prediction, lexical)
            for name, lexical in (("nfc_whitespace_collapsed", False),
                                  ("split_all_unicode_punctuation", True))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    metrics = evaluate(args.reference.read_text(encoding="utf-8-sig"),
                       args.prediction.read_text(encoding="utf-8-sig"))
    if args.output:
        args.output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf8")
    for name, values in metrics.items():
        print(f"{name}  CER {values['cer']:.3%}  WER {values['wer']:.3%}")
