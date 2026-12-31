import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

_AR_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_EN_CHAR_RE = re.compile(r"[A-Za-z]")


def _classify_script_lang(text: str) -> Optional[str]:
    """Detect whether text is purely/predominantly Arabic ('ar'), English ('en'), or mixed."""
    ar_count = len(_AR_CHAR_RE.findall(text))
    en_count = len(_EN_CHAR_RE.findall(text))
    if ar_count == 0 and en_count == 0:
        return None
    if ar_count == 0:
        return "en"
    if en_count == 0:
        return "ar"
    if ar_count >= en_count * 2:
        return "ar"
    if en_count >= ar_count * 2:
        return "en"
    return "mixed"


def _split_bilingual_heading(heading: str, lang: str) -> str:
    """Extract the target language portion of bilingual headings ('EN | AR > Sub EN | Sub AR')."""
    if not heading:
        return ""
    resolved_parts: List[str] = []
    for part in heading.split(" > "):
        if "|" in part:
            left, right = [seg.strip() for seg in part.split("|", 1)]
            left_lang = _classify_script_lang(left)
            right_lang = _classify_script_lang(right)
            if lang == "ar":
                if right_lang == "ar" or (left_lang != "ar" and right):
                    resolved_parts.append(right)
                elif left_lang == "ar":
                    resolved_parts.append(left)
                else:
                    resolved_parts.append(part.strip())
            else:
                if left_lang == "en" or (right_lang != "en" and left):
                    resolved_parts.append(left)
                elif right_lang == "en":
                    resolved_parts.append(right)
                else:
                    resolved_parts.append(part.strip())
        else:
            resolved_parts.append(part.strip())
    return " > ".join(p for p in resolved_parts if p)


def _group_paragraphs_by_language(body: str) -> Dict[str, List[str]]:
    """Separate section body paragraphs into pure 'en' and 'ar' lists with zero cross-language leakage."""
    grouped: Dict[str, List[str]] = {"en": [], "ar": []}
    for raw_para in re.split(r"\n{2,}", body):
        para = raw_para.strip()
        if not para:
            continue
        lang = _classify_script_lang(para)
        if lang in ("en", "ar"):
            grouped[lang].append(para)
        elif lang == "mixed":
            en_lines: List[str] = []
            ar_lines: List[str] = []
            for line in para.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                line_lang = _classify_script_lang(stripped)
                if line_lang == "ar":
                    ar_lines.append(stripped)
                elif line_lang == "en":
                    en_lines.append(stripped)
                else:
                    # Truly balanced line: fall back to dominant script
                    target = (
                        "ar"
                        if len(_AR_CHAR_RE.findall(stripped)) >= len(_EN_CHAR_RE.findall(stripped))
                        else "en"
                    )
                    (ar_lines if target == "ar" else en_lines).append(stripped)
            if en_lines:
                grouped["en"].append("\n".join(en_lines))
            if ar_lines:
                grouped["ar"].append("\n".join(ar_lines))
        else:
            # Neutral punctuation/numbers-only block: preserve alongside English default
            grouped["en"].append(para)
    return grouped


def _build_chunks_for_paragraphs(
    paragraphs: List[str],
    heading: str,
    base_meta: Dict[str, Any],
    lang: str,
    max_chars: int,
    overlap_chars: int,
) -> List["KBChunk"]:
    if not paragraphs:
        return []

    chunks: List[KBChunk] = []
    header_prefix = f"[{heading}]\n" if heading else ""
    chunk_meta = {**base_meta, "section": heading, "lang": lang}
    joined = "\n\n".join(paragraphs)
    full_text = f"{header_prefix}{joined}"

    if len(full_text) <= max_chars:
        chunks.append(KBChunk(text=full_text, metadata=chunk_meta))
        return chunks

    buf = ""
    for para in paragraphs:
        candidate = f"{buf}\n\n{para}".strip() if buf else para
        if len(header_prefix) + len(candidate) <= max_chars:
            buf = candidate
        else:
            if buf:
                chunks.append(KBChunk(text=f"{header_prefix}{buf}", metadata=dict(chunk_meta)))
            tail = buf[-overlap_chars:].strip() if buf and overlap_chars > 0 else ""
            buf = f"{tail}\n\n{para}".strip() if tail else para
    if buf:
        chunks.append(KBChunk(text=f"{header_prefix}{buf}", metadata=dict(chunk_meta)))
    return chunks


@dataclass
class KBChunk:
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class ChunkBuilder:
    """
    Lightweight, structure-aware Markdown chunker for bilingual medical KB documents.
    Splits bilingual sections into clean single-language chunks ('en' and 'ar') while
    preserving document & section headings inside each chunk for high-precision retrieval.
    """

    @staticmethod
    def split_markdown(
        content: str,
        source_name: str,
        max_chars: int = 900,
        overlap_chars: int = 120,
    ) -> List[KBChunk]:
        if not content or not content.strip():
            return []

        lines = content.splitlines()
        doc_title = ""
        base_meta: Dict[str, Any] = {"source": source_name}

        # Parse simple YAML-like frontmatter if present (specialty, keywords)
        start_idx = 0
        if lines and lines[0].strip() == "---":
            for i in range(1, min(len(lines), 15)):
                if lines[i].strip() == "---":
                    start_idx = i + 1
                    break
                if ":" in lines[i]:
                    k, v = lines[i].split(":", 1)
                    base_meta[k.strip().lower()] = v.strip()

        sections: List[Dict[str, str]] = []
        current_heading = ""
        current_lines: List[str] = []

        for line in lines[start_idx:]:
            if line.startswith("# "):
                doc_title = line[2:].strip()
                if current_lines:
                    sections.append({"heading": current_heading, "body": "\n".join(current_lines).strip()})
                    current_lines = []
                current_heading = doc_title
            elif line.startswith("## "):
                if current_lines:
                    sections.append({"heading": current_heading, "body": "\n".join(current_lines).strip()})
                    current_lines = []
                sub = line[3:].strip()
                current_heading = f"{doc_title} > {sub}" if doc_title else sub
            else:
                current_lines.append(line)

        if current_lines:
            sections.append({"heading": current_heading, "body": "\n".join(current_lines).strip()})

        chunks: List[KBChunk] = []
        for sec in sections:
            body = sec["body"]
            if not body:
                continue
            raw_heading = sec["heading"]
            grouped = _group_paragraphs_by_language(body)
            for lang_code in ("en", "ar"):
                paras = grouped[lang_code]
                if not paras:
                    continue
                loc_heading = _split_bilingual_heading(raw_heading, lang_code)
                chunks.extend(
                    _build_chunks_for_paragraphs(
                        paragraphs=paras,
                        heading=loc_heading,
                        base_meta=base_meta,
                        lang=lang_code,
                        max_chars=max_chars,
                        overlap_chars=overlap_chars,
                    )
                )

        return chunks
