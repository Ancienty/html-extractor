"""
Local Data Generation Script for HTML Extractor (Structured Fast-Path)

Generates ChatML training data directly from JSON-LD / OpenGraph metadata.
No teacher model is required; labels exactly match the fast-path output.
"""

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Optional

import markdownify
from bs4 import BeautifulSoup
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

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

MAX_MARKDOWN_CHARS = 4000
ARTICLE_TYPES = {"newsarticle", "article", "blogposting", "webpage"}


def preprocess_html(raw_html: str) -> tuple[str, dict, list[dict]]:
    meta_tags: dict[str, str] = {}
    json_ld_data: list[dict] = []

    try:
        soup = BeautifulSoup(raw_html, "lxml")
    except Exception:
        soup = BeautifulSoup(raw_html, "html.parser")

    for meta in soup.find_all("meta"):
        prop = meta.get("property", "")
        name = meta.get("name", "")
        content = meta.get("content", "")
        if prop and content:
            meta_tags[prop] = content
        if name and content:
            meta_tags[name] = content

    canonical = soup.find("link", rel=lambda x: x and "canonical" in x.lower())
    if canonical and canonical.get("href"):
        meta_tags["canonical_url"] = canonical.get("href")

    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or "{}")
            if isinstance(data, dict):
                json_ld_data.append(data)
            elif isinstance(data, list):
                json_ld_data.extend([d for d in data if isinstance(d, dict)])
        except Exception:
            continue

    for tag in soup.find_all(["script", "style", "nav", "footer", "header", "aside", "iframe", "noscript", "svg"]):
        tag.decompose()

    body = soup.find("body") or soup
    markdown = markdownify.markdownify(
        str(body),
        heading_style="ATX",
        strip=["script", "style", "nav", "footer"]
    )
    markdown = re.sub(r"\n{3,}", "\n\n", markdown).strip()
    if len(markdown) > MAX_MARKDOWN_CHARS:
        markdown = markdown[:MAX_MARKDOWN_CHARS] + "\n\n[Content truncated...]"

    return markdown, meta_tags, json_ld_data


def sanitize(value: Optional[str], max_len: int = 500) -> Optional[str]:
    if not value:
        return None
    value = str(value).strip().replace("\xa0", " ")
    if not value:
        return None
    if len(value) > max_len:
        value = value[:max_len].rstrip() + "..."
    return value


def build_structured_target(meta_tags: dict, json_ld: list[dict]) -> Optional[dict]:
    def from_json_ld() -> Optional[dict]:
        for item in json_ld:
            if not isinstance(item, dict):
                continue
            types = item.get("@type") or item.get("type")
            if isinstance(types, str):
                types = [types]
            if not types:
                continue
            if not any(isinstance(t, str) and t.lower() in ARTICLE_TYPES for t in types):
                continue

            title = sanitize(item.get("headline") or item.get("name"))
            if not title:
                continue
            date = sanitize(item.get("datePublished") or item.get("dateCreated") or item.get("dateModified"))
            description = sanitize(item.get("description") or item.get("abstract"))

            image = item.get("image")
            image_url = None
            if isinstance(image, str):
                image_url = image
            elif isinstance(image, dict):
                image_url = image.get("url") or image.get("contentUrl")
            elif isinstance(image, list) and image:
                first_img = image[0]
                if isinstance(first_img, str):
                    image_url = first_img
                elif isinstance(first_img, dict):
                    image_url = first_img.get("url") or first_img.get("contentUrl")

            publisher = item.get("publisher")
            source_name = None
            if isinstance(publisher, dict):
                source_name = sanitize(publisher.get("name"), 200)
            elif isinstance(publisher, str):
                source_name = sanitize(publisher, 200)

            article_url = item.get("url")
            if isinstance(article_url, dict):
                article_url = article_url.get("@id") or article_url.get("url")

            return {
                "title": title,
                "date": date,
                "description": description,
                "image_url": image_url,
                "source_name": source_name,
                "article_url": article_url,
            }
        return None

    def from_meta() -> Optional[dict]:
        title = sanitize(meta_tags.get("og:title") or meta_tags.get("twitter:title") or meta_tags.get("title"))
        if not title:
            return None
        description = sanitize(meta_tags.get("og:description") or meta_tags.get("twitter:description") or meta_tags.get("description"))
        return {
            "title": title,
            "date": sanitize(meta_tags.get("article:published_time") or meta_tags.get("article:modified_time")),
            "description": description,
            "image_url": meta_tags.get("og:image") or meta_tags.get("twitter:image"),
            "source_name": sanitize(meta_tags.get("og:site_name")),
            "article_url": meta_tags.get("og:url") or meta_tags.get("canonical_url"),
        }

    target = from_json_ld() or from_meta()
    if not target:
        return None
    if not target.get("title"):
        return None
    if not target.get("description") and not target.get("date"):
        return None
    return target


def format_metadata_section(meta_tags: dict) -> str:
    if not meta_tags:
        return "METADATA:\nNo metadata available"
    lines = ["METADATA:"]
    key_map = {
        "og:title": "Title",
        "og:description": "Description",
        "og:image": "Image",
        "og:url": "URL",
        "og:site_name": "Source",
        "article:published_time": "Date",
    }
    seen = set()
    for key, label in key_map.items():
        if key in meta_tags and meta_tags[key]:
            value = str(meta_tags[key])[:200]
            if value not in seen:
                lines.append(f"- {label}: {value}")
                seen.add(value)
    return "\n".join(lines) if len(lines) > 1 else "METADATA:\nNo metadata available"


def generate_examples(input_dir: Path, limit: Optional[int]) -> list[dict]:
    files = sorted(input_dir.glob("*.html"))
    if limit:
        files = files[:limit]
    logger.info("Processing %d HTML files", len(files))

    examples: list[dict] = []
    skipped = 0

    for html_file in tqdm(files, desc="Generating"):
        try:
            html = html_file.read_text(encoding="utf-8", errors="ignore")
            if len(html) < 500:
                skipped += 1
                continue
            markdown, meta_tags, json_ld = preprocess_html(html)
            if len(markdown) < 100:
                skipped += 1
                continue
            target = build_structured_target(meta_tags, json_ld)
            if not target:
                skipped += 1
                continue
            if not target.get("description"):
                first_para = markdown.split("\n\n", 1)[0]
                if first_para:
                    snippet = first_para[:500].strip()
                    target["description"] = snippet + ("..." if len(first_para) > 500 else "")

            user_content = USER_TEMPLATE.format(
                metadata_section=format_metadata_section(meta_tags),
                content=markdown
            )

            examples.append({
                "conversations": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}
                ],
                "source_file": html_file.name
            })
        except Exception as exc:
            skipped += 1
            logger.warning("Error processing %s: %s", html_file.name, exc)

    logger.info("Generated %d examples (skipped %d)", len(examples), skipped)
    if not examples:
        raise ValueError("No training examples generated. Check HTML metadata.")
    return examples


def main():
    parser = argparse.ArgumentParser(description="Generate training data from HTML files")
    parser.add_argument("--input-dir", required=True, help="Directory containing HTML files")
    parser.add_argument("--output", default="train.jsonl", help="Output JSONL file")
    parser.add_argument("--limit", type=int, help="Limit number of files processed")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    examples = generate_examples(input_dir, args.limit)

    with open(args.output, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    sample = json.loads(examples[0]["conversations"][2]["content"])
    logger.info("Sample title: %s", sample.get("title", "N/A"))
    logger.info("Saved %d examples to %s", len(examples), args.output)


if __name__ == "__main__":
    main()
{
  "cells": [],
  "metadata": {
    "language_info": {
      "name": "python"
    }
  },
  "nbformat": 4,
  "nbformat_minor": 2
}