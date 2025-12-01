"""
Centralized configuration for HTML Extractor.

This module contains all shared constants, prompt templates, and utility functions
used across data generation, training, and inference.

Architecture: Qwen2.5-0.5B-Instruct with Unsloth
Format: ChatML (standard for Qwen models)
"""

import json
from typing import Optional
from dataclasses import dataclass, field


# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

# Model identifiers
DEFAULT_MODEL = "unsloth/Qwen2.5-0.5B-Instruct"
# Legacy constant (kept for compatibility with older scripts).
# Data generation now relies on structured extraction, no teacher model.
TEACHER_MODEL = "structured_fast_path"

# Token limits
MAX_INPUT_TOKENS = 2048  # Qwen supports longer context
MAX_OUTPUT_TOKENS = 512
MAX_MARKDOWN_CHARS = 4000  # More content for better extraction
MAX_METADATA_CHARS = 500

# LoRA configuration
LORA_R = 16
LORA_ALPHA = 16
LORA_DROPOUT = 0.0
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# Training defaults
DEFAULT_EPOCHS = 3  # LoRA needs fewer epochs
DEFAULT_LEARNING_RATE = 2e-4  # Standard for LoRA
DEFAULT_BATCH_SIZE = 4
DEFAULT_GRADIENT_ACCUMULATION = 4


# =============================================================================
# CHATML PROMPT TEMPLATES
# =============================================================================

SYSTEM_PROMPT = """You are a JSON extraction engine. Extract article metadata from the provided content and output ONLY valid JSON.

Required fields:
- title: Article headline
- date: Publication date (ISO format preferred)
- description: Brief summary or first paragraph
- image_url: Main image URL if available
- source_name: Publisher/website name
- article_url: Original article URL if available

Rules:
- Output ONLY the JSON object, no markdown, no explanation
- Use null for missing fields
- Keep description under 500 characters"""

USER_TEMPLATE = """Extract article metadata from this content:

{metadata_section}

CONTENT:
{content}"""

# ChatML format tokens
CHATML_START = "<|im_start|>"
CHATML_END = "<|im_end|>"


# =============================================================================
# OUTPUT SCHEMA
# =============================================================================

@dataclass
class ExtractedArticle:
    """Schema for extracted article data."""
    title: Optional[str] = None
    date: Optional[str] = None
    description: Optional[str] = None
    image_url: Optional[str] = None
    source_name: Optional[str] = None
    article_url: Optional[str] = None
    
    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "date": self.date,
            "description": self.description,
            "image_url": self.image_url,
            "source_name": self.source_name,
            "article_url": self.article_url
        }
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)
    
    @classmethod
    def from_dict(cls, data: dict) -> "ExtractedArticle":
        return cls(
            title=data.get("title"),
            date=data.get("date"),
            description=data.get("description"),
            image_url=data.get("image_url"),
            source_name=data.get("source_name"),
            article_url=data.get("article_url")
        )


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def format_metadata_section(meta_tags: Optional[dict]) -> str:
    """Format extracted meta tags into a readable section for the prompt."""
    if not meta_tags:
        return "METADATA:\nNo metadata available"
    
    lines = ["METADATA:"]
    
    # Map meta tag keys to readable names
    key_map = {
        "og:title": "Title",
        "og:description": "Description", 
        "og:image": "Image",
        "og:url": "URL",
        "og:site_name": "Source",
        "twitter:title": "Title",
        "twitter:description": "Description",
        "twitter:image": "Image",
        "article:published_time": "Date",
        "article:modified_time": "Modified",
        "author": "Author",
    }
    
    seen_values = set()
    for key, label in key_map.items():
        if key in meta_tags and meta_tags[key]:
            value = str(meta_tags[key])[:200]  # Truncate long values
            if value not in seen_values:
                lines.append(f"- {label}: {value}")
                seen_values.add(value)
    
    if len(lines) == 1:
        lines.append("No metadata available")
    
    return "\n".join(lines)


def create_user_message(content: str, meta_tags: Optional[dict] = None) -> str:
    """Create the user message for the ChatML conversation."""
    metadata_section = format_metadata_section(meta_tags)
    
    # Truncate content if needed
    if len(content) > MAX_MARKDOWN_CHARS:
        content = content[:MAX_MARKDOWN_CHARS] + "\n\n[Content truncated...]"
    
    return USER_TEMPLATE.format(
        metadata_section=metadata_section,
        content=content
    )


def create_chatml_conversation(
    content: str,
    meta_tags: Optional[dict] = None,
    target_json: Optional[str] = None
) -> list[dict]:
    """
    Create a ChatML-formatted conversation for training or inference.
    
    Args:
        content: Cleaned markdown content
        meta_tags: Extracted metadata dictionary
        target_json: Target JSON string (for training only)
    
    Returns:
        List of message dictionaries in ChatML format
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": create_user_message(content, meta_tags)}
    ]
    
    if target_json:
        messages.append({"role": "assistant", "content": target_json})
    
    return messages


def format_chatml_prompt(messages: list[dict], add_generation_prompt: bool = False) -> str:
    """
    Format messages into ChatML string format.
    
    Args:
        messages: List of message dictionaries
        add_generation_prompt: If True, append assistant start token for generation
    
    Returns:
        Formatted ChatML string
    """
    formatted = ""
    
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        formatted += f"{CHATML_START}{role}\n{content}{CHATML_END}\n"
    
    if add_generation_prompt:
        # Force JSON output by starting with opening brace
        formatted += f"{CHATML_START}assistant\n{{"
    
    return formatted


def parse_json_response(response: str) -> Optional[dict]:
    """
    Parse JSON from model response, handling common issues.
    
    Args:
        response: Raw model output
    
    Returns:
        Parsed dictionary or None if parsing fails
    """
    if not response:
        return None
    
    # Clean up response
    text = response.strip()
    
    # If response was forced to start with {, we may have double {
    if text.startswith("{{"):
        text = text[1:]
    
    # Find JSON boundaries
    start = text.find("{")
    end = text.rfind("}") + 1
    
    if start == -1 or end == 0:
        return None
    
    json_str = text[start:end]
    
    try:
        data = json.loads(json_str)
        
        # Validate it has expected structure
        if isinstance(data, dict):
            # Check for at least one valid field
            valid_fields = ["title", "date", "description", "image_url", "source_name", "article_url"]
            if any(data.get(f) for f in valid_fields):
                return data
        
        return None
        
    except json.JSONDecodeError:
        # Try to fix common issues
        try:
            # Replace single quotes with double quotes
            fixed = json_str.replace("'", '"')
            data = json.loads(fixed)
            if isinstance(data, dict):
                return data
        except:
            pass
        
        return None


def validate_training_example(example: dict) -> bool:
    """
    Validate a training example has required fields.
    
    Args:
        example: Dictionary with 'conversations' key
    
    Returns:
        True if valid, False otherwise
    """
    if "conversations" not in example:
        return False
    
    convs = example["conversations"]
    if len(convs) < 3:
        return False
    
    # Check for required roles
    roles = [c.get("role") for c in convs]
    if roles != ["system", "user", "assistant"]:
        return False
    
    # Validate assistant response is valid JSON
    assistant_content = convs[2].get("content", "")
    parsed = parse_json_response(assistant_content)
    
    if not parsed:
        return False
    
    # Must have at least title
    if not parsed.get("title"):
        return False
    
    return True


# =============================================================================
# LEGACY COMPATIBILITY
# =============================================================================

# These functions maintain compatibility with existing code

def create_extraction_prompt(content: str, meta_tags: Optional[dict] = None) -> str:
    """
    Legacy function for T5-style prompt creation.
    Now returns the user message content for backward compatibility.
    """
    return create_user_message(content, meta_tags)


# Export for easy imports
__all__ = [
    "DEFAULT_MODEL",
    "TEACHER_MODEL",
    "MAX_INPUT_TOKENS",
    "MAX_OUTPUT_TOKENS",
    "MAX_MARKDOWN_CHARS",
    "SYSTEM_PROMPT",
    "LORA_R",
    "LORA_ALPHA",
    "LORA_TARGET_MODULES",
    "DEFAULT_EPOCHS",
    "DEFAULT_LEARNING_RATE",
    "ExtractedArticle",
    "create_chatml_conversation",
    "format_chatml_prompt",
    "parse_json_response",
    "validate_training_example",
    "create_extraction_prompt",
    "create_user_message",
    "format_metadata_section",
]
