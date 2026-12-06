"""
transliteration.py

Responsible for exactly one thing in the pipeline:

    Devanagari (source_text)  --->  Unicode IAST (iast_text)

This module is intentionally isolated from rendering, augmentation, and
metadata concerns. It should never be asked to know about fonts, images,
or file paths.

Design principles honored here:
  - Uses a well-maintained third-party transliteration library
    (indic_transliteration) instead of hand-rolled Sanskrit/Devanagari
    transliteration rules.
  - Deterministic: the same Devanagari input always produces the same
    IAST output, so results are safe to cache/store in metadata.csv.
  - No manual typing of IAST is ever required anywhere in the pipeline.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate


# Diacritics/characters that must survive the round trip. Used by
# validate_iast() and by the dataset validator (validator.py) to catch
# silent transliteration failures (e.g. library returning raw Devanagari
# unchanged, or stripping combining marks).
EXPECTED_IAST_CHARACTERS = set(
    "āīūṛṝḷḹṅñṭḍṇśṣṃḥṁ" "ŏĕ"
)


# indic_transliteration's DEVANAGARI->IAST scheme is built for classical
# Sanskrit, which never uses these "candra" (nasalized/foreign-sound)
# marks -- they're modern Hindi/Nepali extensions used to spell loanword
# vowels (e.g. डॉक्टर "doctor", हाॅ colloquial "yes"). The library has no
# mapping rule for them and leaves them as raw, un-transliterated
# Devanagari in its output, which validate_iast() then correctly flags
# as invalid (leftover U+0900-U+097F codepoints).
#
# Convention chosen here: extend IAST with a breve (the diacritic IAST
# and related Sanskritist romanization schemes already use to mark a
# "short/foreign" vowel quality) rather than inventing an unrelated
# symbol. The independent letter and its dependent vowel-sign form both
# represent the same vowel quality (matching how existing Devanagari
# vowel/mātrā pairs already collapse to one IAST letter, e.g. अ/ా both
# -> "a"), so both map to the same output character:
#
#   ऑ / ॉ  (LETTER / VOWEL SIGN CANDRA O)  -> ŏ  (U+014F)
#   ऍ / ॅ  (LETTER / VOWEL SIGN CANDRA E)  -> ĕ  (U+0115)
CANDRA_VOWEL_MAP: dict[str, str] = {
    "\u0911": "ŏ",  # ऑ DEVANAGARI LETTER CANDRA O
    "\u0949": "ŏ",  # ॉ DEVANAGARI VOWEL SIGN CANDRA O
    "\u090D": "ĕ",  # ऍ DEVANAGARI LETTER CANDRA E
    "\u0945": "ĕ",  # ॅ DEVANAGARI VOWEL SIGN CANDRA E
}


class TransliterationError(Exception):
    """Raised when Devanagari text cannot be safely converted to IAST."""


@dataclass(frozen=True)
class TransliterationResult:
    source_text: str
    iast_text: str


def devanagari_to_iast(source_text: str) -> str:
    """
    Convert a Devanagari string to Unicode IAST.

    Parameters
    ----------
    source_text: str
        Devanagari text (a character, word, or eventually a phrase/sentence).

    Returns
    -------
    str
        The IAST transliteration, NFC-normalized.

    Raises
    ------
    TransliterationError
        If the input is empty/whitespace, or if the library fails to
        produce a plausible IAST result (e.g. output identical to input,
        which usually indicates non-Devanagari input slipped through).
    """
    if source_text is None:
        raise TransliterationError("source_text is None")

    stripped = source_text.strip()
    if not stripped:
        raise TransliterationError("source_text is empty or whitespace-only")

    try:
        iast_text = transliterate(stripped, sanscript.DEVANAGARI, sanscript.IAST)
    except Exception as exc:  # library-level failure
        raise TransliterationError(
            f"Transliteration failed for {stripped!r}: {exc}"
        ) from exc

    # The library passes candra vowel marks through unconverted (see
    # CANDRA_VOWEL_MAP above) -- patch those specific leftover codepoints
    # rather than leaving them as raw Devanagari.
    for devanagari_ch, iast_repl in CANDRA_VOWEL_MAP.items():
        if devanagari_ch in iast_text:
            iast_text = iast_text.replace(devanagari_ch, iast_repl)

    iast_text = unicodedata.normalize("NFC", iast_text)

    if not iast_text.strip():
        raise TransliterationError(
            f"Transliteration produced empty output for {stripped!r}"
        )

    if iast_text == stripped:
        # If nothing changed at all, the input was very likely not
        # Devanagari (or contained characters sanscript couldn't map),
        # which would silently poison metadata/labels downstream.
        raise TransliterationError(
            f"Transliteration did not change input {stripped!r}; "
            "input may not be valid Devanagari"
        )

    return iast_text


def validate_iast(iast_text: str) -> bool:
    """
    Sanity-check that an IAST string is well-formed Unicode text.

    This is a lightweight structural check (used by validator.py), not a
    linguistic correctness check. It confirms:
      - the string is non-empty
      - it round-trips through NFC normalization unchanged
      - it does not contain leftover Devanagari (U+0900-U+097F) codepoints,
        which would indicate a partial/failed transliteration.
    """
    if not iast_text or not iast_text.strip():
        return False

    if unicodedata.normalize("NFC", iast_text) != iast_text:
        return False

    for ch in iast_text:
        if "\u0900" <= ch <= "\u097F":
            return False

    return True


def transliterate_row(source_text: str) -> TransliterationResult:
    """Convenience wrapper returning both source and IAST together."""
    iast_text = devanagari_to_iast(source_text)
    return TransliterationResult(source_text=source_text, iast_text=iast_text)


if __name__ == "__main__":
    # Quick manual smoke test: python scripts/transliteration.py
    samples = [
        "कृष्ण",
        "संस्कृत",
        "विद्यालय",
        "कलम",
        "क्ष",
        "त्र",
        "ज्ञ",
        "क",
        "ख",
    ]
    for s in samples:
        result = transliterate_row(s)
        ok = validate_iast(result.iast_text)
        print(f"{result.source_text} -> {result.iast_text}  [valid={ok}]")