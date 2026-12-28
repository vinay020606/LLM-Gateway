"""
PII masking for payload storage.
Replaces detected PII with typed placeholders before writing to the database.
Reuses the same patterns as rules/engine.py so detection and masking stay in sync.
"""
import re

_MASKS = [
    (re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'), '[EMAIL]'),
    (re.compile(r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b'), '[PHONE]'),
    (re.compile(r'\b\d{3}-\d{2}-\d{4}\b'), '[SSN]'),
    (re.compile(r'\bcard\s*(?:number|num|#)?\s*:?\s*\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b', re.I), '[CARD]'),
    (re.compile(r'\bpassword\s*[:=]\s*\S+', re.I), '[PASSWORD]'),
]


def mask_text(text: str) -> str:
    for pattern, placeholder in _MASKS:
        text = pattern.sub(placeholder, text)
    return text


def mask_messages(messages: list) -> list:
    """Return serialisable message dicts with PII replaced in text content."""
    result = []
    for msg in messages:
        content = msg.content if hasattr(msg, 'content') else msg.get('content', '')
        role = msg.role if hasattr(msg, 'role') else msg.get('role', 'user')
        if isinstance(content, str):
            result.append({"role": role, "content": mask_text(content)})
        elif isinstance(content, list):
            masked_blocks = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    masked_blocks.append({**block, "text": mask_text(block.get("text", ""))})
                else:
                    masked_blocks.append(block)
            result.append({"role": role, "content": masked_blocks})
        else:
            result.append({"role": role, "content": content})
    return result
