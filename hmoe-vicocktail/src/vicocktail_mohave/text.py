import unicodedata


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    return " ".join(
        "".join(" " if unicodedata.category(char).startswith("P") else char for char in text).split()
    )
