"""
Module 1: The "Janitor" - HTML Preprocessor
============================================
Hybrid Fast-Path preprocessing for ML pipelines.
Extracts structured data (JSON-LD, Meta tags) and converts HTML to Markdown.

IMPORTANT: This module's clean_content output MUST match the training data format.
Changes here affect model inference quality.
"""

import re
import json
import logging
from typing import Optional, TypedDict, Any
from bs4 import BeautifulSoup, Comment, Tag
from dataclasses import dataclass, field

# Import shared config
try:
    from config import MAX_MARKDOWN_CHARS
except ImportError:
    MAX_MARKDOWN_CHARS = 3000  # Fallback

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ============================================================================
# Output Types
# ============================================================================

@dataclass
class PreprocessedContent:
    """
    Structured output from the preprocessor.
    Contains all extracted data for the waterfall priority system.
    """
    is_xml: bool = False                          # True if input was RSS/XML
    xml_data: dict = field(default_factory=dict)  # Extracted data if is_xml is True
    json_ld: list = field(default_factory=list)   # List of extracted JSON-LD objects
    meta_tags: dict = field(default_factory=dict) # Dictionary of OpenGraph/Meta tags
    clean_content: str = ""                       # The Markdown text for the ML model (Fallback)
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "is_xml": self.is_xml,
            "xml_data": self.xml_data,
            "json_ld": self.json_ld,
            "meta_tags": self.meta_tags,
            "clean_content": self.clean_content
        }


# ============================================================================
# XML/RSS Detection and Parsing
# ============================================================================

def _is_xml_or_rss(content: str) -> bool:
    """
    Check if the content is XML or RSS format.
    
    Args:
        content: Raw content string
    
    Returns:
        True if content appears to be XML/RSS
    """
    stripped = content.strip()[:500].lower()
    return (
        stripped.startswith('<?xml') or
        stripped.startswith('<rss') or
        stripped.startswith('<feed') or
        '<rss' in stripped[:200] or
        '<feed' in stripped[:200] or
        'xmlns:atom' in stripped[:500]
    )


def _parse_xml_rss(content: str) -> dict:
    """
    Parse RSS/XML content and extract structured data.
    
    Args:
        content: Raw RSS/XML string
    
    Returns:
        Dictionary with extracted data
    """
    try:
        import feedparser
        feed = feedparser.parse(content)
        
        result = {
            "feed_title": feed.feed.get("title"),
            "feed_description": feed.feed.get("description") or feed.feed.get("subtitle"),
            "feed_link": feed.feed.get("link"),
            "feed_image": None,
            "entries": []
        }
        
        # Extract feed image
        if hasattr(feed.feed, 'image') and feed.feed.image:
            result["feed_image"] = feed.feed.image.get("href") or feed.feed.image.get("url")
        
        # Extract entries
        for entry in feed.entries[:10]:  # Limit to first 10 entries
            entry_data = {
                "title": entry.get("title"),
                "description": entry.get("description") or entry.get("summary"),
                "link": entry.get("link"),
                "published": entry.get("published") or entry.get("updated"),
                "author": entry.get("author"),
            }
            
            # Extract media/image if available
            if hasattr(entry, 'media_content') and entry.media_content:
                entry_data["image_url"] = entry.media_content[0].get("url")
            elif hasattr(entry, 'enclosures') and entry.enclosures:
                for enc in entry.enclosures:
                    if enc.get("type", "").startswith("image"):
                        entry_data["image_url"] = enc.get("href") or enc.get("url")
                        break
            
            result["entries"].append(entry_data)
        
        return result
        
    except ImportError:
        logger.warning("feedparser not installed. Install with: pip install feedparser")
        return {}
    except Exception as e:
        logger.warning(f"Failed to parse RSS/XML: {e}")
        return {}


# ============================================================================
# JSON-LD Extraction
# ============================================================================

def _extract_json_ld(soup: BeautifulSoup) -> list:
    """
    Extract all JSON-LD structured data from the HTML.
    
    Args:
        soup: BeautifulSoup parsed HTML
    
    Returns:
        List of parsed JSON-LD objects
    """
    json_ld_objects = []
    
    for script in soup.find_all('script', {'type': 'application/ld+json'}):
        try:
            if script.string:
                # Clean the JSON string
                json_str = script.string.strip()
                data = json.loads(json_str)
                
                # Handle @graph structure
                if '@graph' in data:
                    json_ld_objects.extend(data['@graph'])
                elif isinstance(data, list):
                    json_ld_objects.extend(data)
                else:
                    json_ld_objects.append(data)
                    
        except json.JSONDecodeError as e:
            logger.debug(f"Failed to parse JSON-LD: {e}")
            continue
        except Exception as e:
            logger.debug(f"Error extracting JSON-LD: {e}")
            continue
    
    return json_ld_objects


# ============================================================================
# Meta Tags Extraction
# ============================================================================

# Mapping of meta tag names/properties to standardized keys
META_TAG_MAPPING = {
    # OpenGraph
    'og:title': 'title',
    'og:description': 'description',
    'og:image': 'image_url',
    'og:image:secure_url': 'image_url',
    'og:url': 'article_url',
    'og:site_name': 'source_name',
    'article:published_time': 'date',
    'article:modified_time': 'date_modified',
    'article:author': 'author',
    'article:section': 'section',
    
    # Twitter Cards
    'twitter:title': 'twitter_title',
    'twitter:description': 'twitter_description',
    'twitter:image': 'twitter_image',
    'twitter:image:src': 'twitter_image',
    'twitter:site': 'twitter_site',
    'twitter:creator': 'twitter_creator',
    
    # Standard meta tags
    'description': 'meta_description',
    'author': 'meta_author',
    'keywords': 'keywords',
    'date': 'meta_date',
    'news_keywords': 'news_keywords',
}


def _extract_meta_tags(soup: BeautifulSoup) -> dict:
    """
    Extract OpenGraph, Twitter Card, and standard meta tags.
    
    Args:
        soup: BeautifulSoup parsed HTML
    
    Returns:
        Dictionary of extracted meta tag values
    """
    meta_tags = {}
    
    # Extract title tag
    title_tag = soup.find('title')
    if title_tag and title_tag.string:
        meta_tags['page_title'] = title_tag.string.strip()
    
    # Extract canonical URL
    canonical = soup.find('link', {'rel': 'canonical'})
    if canonical and canonical.get('href'):
        meta_tags['canonical_url'] = canonical.get('href')
    
    # Extract meta tags
    for meta in soup.find_all('meta'):
        # Property-based (OpenGraph, article)
        prop = meta.get('property', '')
        if prop and prop in META_TAG_MAPPING:
            content = meta.get('content', '').strip()
            if content:
                key = META_TAG_MAPPING[prop]
                if key not in meta_tags:  # Don't overwrite
                    meta_tags[key] = content
        
        # Name-based (Twitter, standard meta)
        name = meta.get('name', '')
        if name and name in META_TAG_MAPPING:
            content = meta.get('content', '').strip()
            if content:
                key = META_TAG_MAPPING[name]
                if key not in meta_tags:
                    meta_tags[key] = content
        
        # itemprop-based (Schema.org microdata)
        itemprop = meta.get('itemprop', '')
        if itemprop:
            content = meta.get('content', '').strip()
            if content:
                itemprop_key = f"itemprop_{itemprop}"
                if itemprop_key not in meta_tags:
                    meta_tags[itemprop_key] = content
    
    return meta_tags


# ============================================================================
# HTML Cleaning and Markdown Conversion
# ============================================================================

# Tags to completely remove (including their content)
STRIP_TAGS = frozenset({
    'script', 'style', 'svg', 'path', 'noscript', 'iframe',
    'canvas', 'video', 'audio', 'map', 'object', 'embed',
    'template', 'slot', 'portal', 'nav', 'footer', 'header',
    'aside', 'form', 'button', 'input', 'select', 'textarea'
})


def _remove_unwanted_elements(soup: BeautifulSoup) -> None:
    """Remove scripts, styles, SVGs, comments, and navigation elements."""
    # Remove comments
    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        comment.extract()

    # Remove unwanted tags
    for tag in soup.find_all(STRIP_TAGS):
        tag.decompose()

    # Remove elements with common ad/navigation classes
    ad_classes = ['ad', 'ads', 'advertisement', 'banner', 'sidebar', 'menu', 
                  'nav', 'navigation', 'footer', 'header', 'social', 'share',
                  'related', 'recommended', 'comment', 'cookie']
    for cls in ad_classes:
        for elem in soup.find_all(class_=lambda x: x and cls in str(x).lower()):
            elem.decompose()


def _html_to_markdown(soup: BeautifulSoup, max_length: int = None) -> str:
    """
    Convert cleaned HTML body to Markdown format.
    
    IMPORTANT: Output format must match training data exactly.
    Uses MAX_MARKDOWN_CHARS from config for consistency.
    
    Args:
        soup: BeautifulSoup with cleaned HTML
        max_length: Maximum length (uses MAX_MARKDOWN_CHARS if None)
    
    Returns:
        Markdown formatted text
    """
    if max_length is None:
        max_length = MAX_MARKDOWN_CHARS
    
    try:
        from markdownify import markdownify as md
        
        # Get body content
        body = soup.find('body')
        if not body:
            body = soup
        
        # Find main content area if available (same order as training)
        main_content = (
            body.find('article') or
            body.find('main') or
            body
        )
        
        # Convert to markdown (same settings as train_modal.py)
        markdown = md(
            str(main_content),
            heading_style="ATX",
            strip=['a', 'img'],  # Strip links and images
        )
        
        # Clean up (same as training)
        markdown = re.sub(r'\n{3,}', '\n\n', markdown)
        markdown = re.sub(r' {2,}', ' ', markdown)
        
        # Truncate to config limit
        if len(markdown) > max_length:
            markdown = markdown[:max_length]
            # Clean truncation at sentence/paragraph
            last_period = markdown.rfind('.')
            last_newline = markdown.rfind('\n')
            cut_point = max(last_period, last_newline)
            if cut_point > max_length * 0.8:
                markdown = markdown[:cut_point + 1]
        
        return markdown.strip()
        
    except ImportError:
        logger.warning("markdownify not installed. Install with: pip install markdownify")
        # Fallback to plain text
        body = soup.find('body') or soup
        text = body.get_text(separator='\n', strip=True)
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text[:max_length].strip()


def _clean_markdown(markdown: str) -> str:
    """Clean up generated markdown."""
    # Remove excessive newlines
    markdown = re.sub(r'\n{3,}', '\n\n', markdown)
    # Remove excessive spaces
    markdown = re.sub(r' {2,}', ' ', markdown)
    # Clean up list formatting
    markdown = re.sub(r'\n\s*-\s*\n', '\n', markdown)
    # Remove empty headers
    markdown = re.sub(r'#+\s*\n', '', markdown)
    return markdown


def _collapse_whitespace(text: str) -> str:
    """Collapse multiple whitespaces and newlines."""
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n\s*\n', '\n\n', text)
    return '\n'.join(line.strip() for line in text.split('\n') if line.strip())


# ============================================================================
# Main Preprocessing Function
# ============================================================================

def preprocess_html(
    raw_html: str,
    max_content_length: int = None,  # Uses MAX_MARKDOWN_CHARS from config
    extract_json_ld: bool = True,
    extract_meta: bool = True,
    convert_to_markdown: bool = True
) -> PreprocessedContent:
    """
    Preprocess HTML content with Hybrid Fast-Path strategy.
    
    This function extracts structured data (JSON-LD, meta tags) for fast extraction
    and converts HTML to Markdown for ML model fallback.
    
    Args:
        raw_html: Raw HTML or XML/RSS string
        max_content_length: Maximum length for clean_content
        extract_json_ld: Whether to extract JSON-LD data
        extract_meta: Whether to extract meta tags
        convert_to_markdown: Whether to convert body to Markdown
    
    Returns:
        PreprocessedContent with all extracted data
    
    Example:
        >>> result = preprocess_html(raw_html)
        >>> if result.is_xml:
        ...     # Handle RSS/XML
        >>> elif result.json_ld:
        ...     # Use JSON-LD data
        >>> elif result.meta_tags.get('title'):
        ...     # Use meta tags
        >>> else:
        ...     # Fall back to ML model with clean_content
    """
    result = PreprocessedContent()
    
    if not raw_html or not raw_html.strip():
        return result
    
    # Step 1: Check for XML/RSS
    if _is_xml_or_rss(raw_html):
        result.is_xml = True
        result.xml_data = _parse_xml_rss(raw_html)
        return result
    
    # Step 2: Parse HTML
    try:
        soup = BeautifulSoup(raw_html, 'lxml')
    except Exception:
        try:
            soup = BeautifulSoup(raw_html, 'html.parser')
        except Exception as e:
            logger.warning(f"Failed to parse HTML: {e}")
            return result
    
    # Step 3: Extract JSON-LD
    if extract_json_ld:
        result.json_ld = _extract_json_ld(soup)
    
    # Step 4: Extract Meta Tags
    if extract_meta:
        result.meta_tags = _extract_meta_tags(soup)
    
    # Step 5: Clean HTML and convert to Markdown
    if convert_to_markdown:
        # Create a copy for cleaning (preserve original for meta extraction)
        soup_copy = BeautifulSoup(str(soup), 'lxml')
        _remove_unwanted_elements(soup_copy)
        result.clean_content = _html_to_markdown(soup_copy, max_content_length or MAX_MARKDOWN_CHARS)
    
    return result
        

# ============================================================================
# Legacy Function (Backward Compatibility)
# ============================================================================

def clean_html(
    raw_html: str,
    max_tokens: int = 1024,
    preserve_structure: bool = True
) -> str:
    """
    Legacy function for backward compatibility.
    Returns cleaned HTML/Markdown string for ML model consumption.
    
    Args:
        raw_html: Raw HTML string from a webpage
        max_tokens: Maximum token count for output (approximate)
        preserve_structure: Ignored, kept for backward compatibility
    
    Returns:
        Cleaned Markdown string optimized for model input
    """
    # Approximate max chars from max tokens (rough estimate: 4 chars per token)
    max_chars = max_tokens * 4
    
    result = preprocess_html(
        raw_html,
        max_content_length=max_chars,
        extract_json_ld=False,
        extract_meta=False,
        convert_to_markdown=True
    )
    
    if result.is_xml:
        # For RSS/XML, return a text summary
        entries = result.xml_data.get("entries", [])
        if entries:
            lines = []
            for entry in entries[:5]:
                if entry.get("title"):
                    lines.append(f"# {entry['title']}")
                if entry.get("description"):
                    lines.append(entry['description'][:500])
                lines.append("")
            return "\n".join(lines)[:max_chars]
        return ""
    
    return result.clean_content


def estimate_tokens(text: str) -> int:
    """
    Estimate token count for a text string.
    Uses a simple heuristic (4 chars per token).
    """
    # Simple estimation without loading tokenizer
    return len(text) // 4


# ============================================================================
# CLI for Testing
# ============================================================================

if __name__ == "__main__":
    import sys
    import json
    
    if len(sys.argv) > 1:
        filepath = sys.argv[1]
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            raw = f.read()
        
        result = preprocess_html(raw)
        
        print(f"Original size: {len(raw)} chars")
        print(f"Is XML/RSS: {result.is_xml}")
        print(f"JSON-LD objects: {len(result.json_ld)}")
        print(f"Meta tags: {len(result.meta_tags)}")
        print(f"Clean content length: {len(result.clean_content)} chars")
        
        if result.is_xml:
            print("\n--- XML/RSS Data ---")
            print(json.dumps(result.xml_data, indent=2, ensure_ascii=False)[:2000])
        
        if result.json_ld:
            print("\n--- JSON-LD Data ---")
            for i, obj in enumerate(result.json_ld[:3]):
                print(f"\n[{i+1}] Type: {obj.get('@type', 'Unknown')}")
                print(json.dumps(obj, indent=2, ensure_ascii=False)[:1000])
        
        if result.meta_tags:
            print("\n--- Meta Tags ---")
            for key, value in list(result.meta_tags.items())[:15]:
                print(f"  {key}: {value[:100] if len(str(value)) > 100 else value}")
        
        print("\n--- Clean Content (first 1000 chars) ---")
        print(result.clean_content[:1000])
    else:
        print("Usage: python preprocessor.py <html_file>")
