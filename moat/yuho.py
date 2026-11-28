"""Pull the moat-relevant text sections out of a 有報.

Sections are XBRL text blocks (jpcrp_cor:*TextBlock). They are found by
element name, with the Japanese label as a fallback, from either:
  - the CSV that EDINET converts from XBRL (type=5): UTF-16, tab separated
  - the inline XBRL original (type=1): ix:nonNumeric elements in PublicDoc/*.htm
"""

from __future__ import annotations

import csv
import io
import re
import unicodedata
import zipfile
from html.parser import HTMLParser

# key -> (element name suffix, label keyword, heading shown to the LLM)
SECTIONS: dict[str, tuple[str, str, str]] = {
    "business": ("DescriptionOfBusinessTextBlock", "事業の内容", "事業の内容"),
    "policy": ("BusinessPolicyBusinessEnvironmentIssuesToAddressEtcTextBlock",
               "経営方針", "経営方針、経営環境及び対処すべき課題等"),
    "risks": ("BusinessRisksTextBlock", "事業等のリスク", "事業等のリスク"),
    "mdna": ("ManagementAnalysisOfFinancialPositionOperatingResultsAndCashFlowsTextBlock",
             "経営者による財政状態", "経営者による財政状態、経営成績及びキャッシュ・フローの状況の分析"),
}


def clean(text: str) -> str:
    text = text.replace("\r", "\n").replace("　", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def _which(element: str, label: str) -> str | None:
    for key, (suffix, keyword, _) in SECTIONS.items():
        if element.endswith(":" + suffix) or element.endswith("_" + suffix) or element == suffix:
            return key
    if "テキストブロック" in label:
        for key, (_, keyword, _) in SECTIONS.items():
            if keyword in label:
                return key
    return None


# ---------------------------------------------------------------- CSV (type=5)

def _decode(raw: bytes) -> str:
    for enc in ("utf-16", "utf-8-sig", "cp932"):
        try:
            return raw.decode(enc)
        except UnicodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def sections_from_csv_zip(data: bytes) -> dict[str, str]:
    found: dict[str, str] = {}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        # the 有報 body is the jpcrp file; audit reports (jpaud) come separately
        names.sort(key=lambda n: (0 if "jpcrp" in n.rsplit("/", 1)[-1] else 1, n))
        for name in names:
            text = _decode(z.read(name))
            reader = csv.reader(io.StringIO(text), delimiter="\t")
            header = next(reader, None)
            if not header:
                continue
            header = [h.strip().strip('"') for h in header]
            try:
                i_el, i_label, i_val = header.index("要素ID"), header.index("項目名"), header.index("値")
            except ValueError:
                continue
            i_ctx = header.index("コンテキストID") if "コンテキストID" in header else None
            for row in reader:
                if len(row) <= max(i_el, i_label, i_val):
                    continue
                key = _which(row[i_el].strip(), row[i_label].strip())
                if key is None:
                    continue
                if i_ctx is not None and "Prior" in row[i_ctx]:
                    continue
                val = clean(row[i_val])
                if len(val) > len(found.get(key, "")):
                    found[key] = val
    return found


# ---------------------------------------------------------------- iXBRL (type=1)

class _IxText(HTMLParser):
    """Collects the text inside each <ix:nonNumeric name=...> element."""

    BLOCK = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, list[str], int]] = []  # (name, chunks, depth)
        self.depth = 0
        self.out: list[tuple[str, str]] = []

    def handle_starttag(self, tag, attrs):
        self.depth += 1
        if tag.lower() == "ix:nonnumeric":
            name = dict(attrs).get("name", "")
            self.stack.append((name, [], self.depth))
        elif tag.lower() in self.BLOCK and self.stack:
            self.stack[-1][1].append("\n")

    def handle_startendtag(self, tag, attrs):
        if tag.lower() == "br" and self.stack:
            self.stack[-1][1].append("\n")

    def handle_endtag(self, tag):
        if tag.lower() == "ix:nonnumeric" and self.stack:
            name, chunks, _ = self.stack.pop()
            text = "".join(chunks)
            self.out.append((name, text))
            if self.stack:  # nested: the outer block contains this text too
                self.stack[-1][1].append(text)
        elif tag.lower() in self.BLOCK and self.stack:
            self.stack[-1][1].append("\n")
        self.depth -= 1

    def handle_data(self, data):
        if self.stack:
            self.stack[-1][1].append(data)


def sections_from_xbrl_zip(data: bytes) -> dict[str, str]:
    found: dict[str, str] = {}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in sorted(z.namelist()):
            low = name.lower()
            if "publicdoc" not in low or not (low.endswith(".htm") or low.endswith(".xhtml")):
                continue
            p = _IxText()
            p.feed(z.read(name).decode("utf-8", errors="replace"))
            for el, text in p.out:
                key = _which(el, "")
                if key is None:
                    continue
                val = clean(text)
                if len(val) > len(found.get(key, "")):
                    found[key] = val
    return found


# ---------------------------------------------------------------- matching

_PUNCT = re.compile(r"[、。，．,.・「」『』（）()\[\]【】〔〕:：;；!！?？\"'“”‘’\-－ー―]")


def norm(text: str, strip_punct: bool = False) -> str:
    """For quote matching: NFKC, no whitespace (and optionally no punctuation)."""
    t = unicodedata.normalize("NFKC", text)
    t = re.sub(r"\s+", "", t)
    if strip_punct:
        t = _PUNCT.sub("", t)
    return t


def truncate(sections: dict[str, str], max_chars: int) -> dict[str, str]:
    return {k: v[:max_chars] for k, v in sections.items()}
