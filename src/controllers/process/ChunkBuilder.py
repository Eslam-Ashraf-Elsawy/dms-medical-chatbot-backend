import re
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class KBChunk:
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class ChunkBuilder:
    """
    Lightweight, structure-aware Markdown chunker for bilingual medical KB documents.
    Preserves document & section headings inside each chunk so retrieval keeps clinical context.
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
            heading = sec["heading"]
            full_text = f"[{heading}]\n{body}" if heading else body

            if len(full_text) <= max_chars:
                chunks.append(
                    KBChunk(
                        text=full_text,
                        metadata={**base_meta, "section": heading},
                    )
                )
            else:
                # Split oversized section on paragraph boundaries with sliding overlap
                paragraphs = re.split(r"\n{2,}", body)
                buf = ""
                for para in paragraphs:
                    candidate = f"{buf}\n\n{para}".strip() if buf else para
                    header_prefix = f"[{heading}]\n" if heading else ""
                    if len(header_prefix) + len(candidate) <= max_chars:
                        buf = candidate
                    else:
                        if buf:
                            chunks.append(
                                KBChunk(
                                    text=f"{header_prefix}{buf}",
                                    metadata={**base_meta, "section": heading},
                                )
                            )
                        tail = buf[-overlap_chars:].strip() if buf and overlap_chars > 0 else ""
                        buf = f"{tail}\n\n{para}".strip() if tail else para
                if buf:
                    header_prefix = f"[{heading}]\n" if heading else ""
                    chunks.append(
                        KBChunk(
                            text=f"{header_prefix}{buf}",
                            metadata={**base_meta, "section": heading},
                        )
                    )

        return chunks
