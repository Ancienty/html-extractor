"""
Inference Engine for HTML Extractor

Implements the Hybrid Fast-Path strategy with Qwen2.5-0.5B fallback.

Architecture:
    Path 0: XML/RSS    → Instant extraction from feed
    Path 1: JSON-LD    → Instant extraction from structured data
    Path 2: Meta Tags  → Instant extraction from OpenGraph/Twitter
    Path 3: ML Model   → Qwen2.5-0.5B for content without structured data

Usage:
    from inference import HTMLExtractor, extract_fast
    
    # Full extraction with ML fallback
    extractor = HTMLExtractor()
    result = extractor.extract(html_content)
    
    # Fast-path only (no ML)
    result = extract_fast(html_content)
"""

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Optional, Any
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class ExtractionConfig:
    """Configuration for the extraction engine."""
    model_path: str = "./model_output/final"
    use_fast_path: bool = True
    use_model_fallback: bool = True
    device: str = "auto"  # "auto", "cuda", "cpu"
    max_content_length: int = 4000
    
    # Model settings
    max_new_tokens: int = 512
    temperature: float = 0.1  # Low for deterministic JSON
    
    # GGUF model path (for CPU inference)
    gguf_model_path: Optional[str] = None


@dataclass
class ExtractionResult:
    """Result of article extraction."""
    title: Optional[str] = None
    date: Optional[str] = None
    description: Optional[str] = None
    image_url: Optional[str] = None
    source_name: Optional[str] = None
    article_url: Optional[str] = None
    
    # Metadata about extraction
    extraction_method: str = "none"  # xml, json_ld, meta_tags, model, partial
    extraction_path: int = -1  # 0=xml, 1=json_ld, 2=meta, 3=model, -1=failed
    confidence: float = 0.0
    raw_model_output: Optional[str] = None
    
    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "date": self.date,
            "description": self.description,
            "image_url": self.image_url,
            "source_name": self.source_name,
            "article_url": self.article_url,
            "_meta": {
                "method": self.extraction_method,
                "path": self.extraction_path,
                "confidence": self.confidence
            }
        }
    
    def is_complete(self) -> bool:
        """Check if essential fields are present."""
        return bool(self.title and (self.date or self.description))
    
    def has_url_data(self) -> bool:
        """Check if URL-related data is present."""
        return bool(self.image_url or self.article_url)


# =============================================================================
# PREPROCESSOR (embedded for independence)
# =============================================================================

def preprocess_html(raw_html: str, max_length: int = 4000) -> tuple[str, dict, list]:
    """
    Preprocess HTML to extract markdown content, meta tags, and JSON-LD.
    
    Returns:
        Tuple of (markdown_content, meta_tags_dict, json_ld_list)
    """
    from bs4 import BeautifulSoup
    
    meta_tags = {}
    json_ld_data = []
    
    # Check for XML/RSS
    if raw_html.strip().startswith(('<?xml', '<rss', '<feed')):
        try:
            import feedparser
            feed = feedparser.parse(raw_html)
            if feed.entries:
                entry = feed.entries[0]
                return "", {
                    "_is_feed": True,
                    "og:title": entry.get('title'),
                    "og:description": entry.get('summary', entry.get('description')),
                    "og:url": entry.get('link'),
                    "article:published_time": entry.get('published', entry.get('updated')),
                    "og:site_name": feed.feed.get('title')
                }, []
        except:
            pass
    
    try:
        soup = BeautifulSoup(raw_html, 'lxml')
    except:
        try:
            soup = BeautifulSoup(raw_html, 'html.parser')
        except:
            return "", {}, []
    
    # Extract JSON-LD
    for script in soup.find_all('script', type='application/ld+json'):
        try:
            data = json.loads(script.string or '{}')
            if isinstance(data, dict):
                json_ld_data.append(data)
            elif isinstance(data, list):
                json_ld_data.extend(data)
        except:
            pass
    
    # Extract meta tags
    for meta in soup.find_all('meta'):
        prop = meta.get('property', '')
        name = meta.get('name', '')
        content = meta.get('content', '')
        
        if prop and content:
            meta_tags[prop] = content
        if name and content:
            meta_tags[name] = content
    
    # Remove unwanted elements
    for tag in soup.find_all(['script', 'style', 'nav', 'footer', 'header', 'aside', 'iframe', 'noscript', 'svg']):
        tag.decompose()
    
    # Get body content
    body = soup.find('body') or soup
    
    # Convert to markdown
    try:
        import markdownify
        markdown = markdownify.markdownify(
            str(body),
            heading_style="ATX",
            strip=['script', 'style', 'nav', 'footer']
        )
        markdown = re.sub(r'\n{3,}', '\n\n', markdown)
        markdown = markdown.strip()
        
        if len(markdown) > max_length:
            markdown = markdown[:max_length] + "\n\n[Content truncated...]"
            
    except ImportError:
        # Fallback to plain text
        markdown = body.get_text(separator='\n', strip=True)[:max_length]
    
    return markdown, meta_tags, json_ld_data


# =============================================================================
# FAST-PATH EXTRACTORS
# =============================================================================

def extract_from_json_ld(json_ld_data: list) -> Optional[ExtractionResult]:
    """Extract article data from JSON-LD structured data."""
    for item in json_ld_data:
        if not isinstance(item, dict):
            continue
        
        item_type = item.get('@type', '')
        
        # Check for article types
        if item_type in ('NewsArticle', 'Article', 'BlogPosting', 'WebPage'):
            title = item.get('headline') or item.get('name')
            
            if not title:
                continue
            
            # Extract date
            date = item.get('datePublished') or item.get('dateCreated') or item.get('dateModified')
            
            # Extract description
            description = item.get('description') or item.get('abstract')
            
            # Extract image
            image = item.get('image')
            image_url = None
            if isinstance(image, str):
                image_url = image
            elif isinstance(image, dict):
                image_url = image.get('url') or image.get('contentUrl')
            elif isinstance(image, list) and image:
                first_img = image[0]
                image_url = first_img if isinstance(first_img, str) else first_img.get('url')
            
            # Extract source
            publisher = item.get('publisher', {})
            source_name = None
            if isinstance(publisher, dict):
                source_name = publisher.get('name')
            elif isinstance(publisher, str):
                source_name = publisher
            
            # Extract URL
            article_url = item.get('url') or item.get('mainEntityOfPage')
            if isinstance(article_url, dict):
                article_url = article_url.get('@id') or article_url.get('url')
            
            return ExtractionResult(
                title=title,
                date=date,
                description=description[:500] if description else None,
                image_url=image_url,
                source_name=source_name,
                article_url=article_url,
                extraction_method="json_ld",
                extraction_path=1,
                confidence=0.95
            )
    
    return None


def extract_from_meta_tags(meta_tags: dict) -> Optional[ExtractionResult]:
    """Extract article data from OpenGraph and Twitter meta tags."""
    # Check for feed data first
    if meta_tags.get('_is_feed'):
        return ExtractionResult(
            title=meta_tags.get('og:title'),
            date=meta_tags.get('article:published_time'),
            description=meta_tags.get('og:description'),
            image_url=meta_tags.get('og:image'),
            source_name=meta_tags.get('og:site_name'),
            article_url=meta_tags.get('og:url'),
            extraction_method="xml_feed",
            extraction_path=0,
            confidence=0.90
        )
    
    # Try OpenGraph first
    title = meta_tags.get('og:title') or meta_tags.get('twitter:title')
    
    if not title:
        return None
    
    description = (
        meta_tags.get('og:description') or 
        meta_tags.get('twitter:description') or
        meta_tags.get('description')
    )
    
    return ExtractionResult(
        title=title,
        date=meta_tags.get('article:published_time') or meta_tags.get('article:modified_time'),
        description=description[:500] if description else None,
        image_url=meta_tags.get('og:image') or meta_tags.get('twitter:image'),
        source_name=meta_tags.get('og:site_name'),
        article_url=meta_tags.get('og:url'),
        extraction_method="meta_tags",
        extraction_path=2,
        confidence=0.85
    )


# =============================================================================
# ML MODEL EXTRACTOR
# =============================================================================

class QwenExtractor:
    """ML-based extraction using Qwen2.5-0.5B fine-tuned model."""
    
    def __init__(self, config: ExtractionConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self._loaded = False
        self._device = "cpu"
    
    def _load_model(self):
        """Lazy load the model."""
        if self._loaded:
            return
        
        model_path = self.config.model_path
        
        if not os.path.exists(model_path):
            logger.warning(f"Model not found at {model_path}")
            return
        
        try:
            # Try Unsloth first (fastest)
            try:
                from unsloth import FastLanguageModel
                
                logger.info(f"Loading model with Unsloth from {model_path}")
                
                self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                    model_name=model_path,
                    max_seq_length=2048,
                    load_in_4bit=True,
                    dtype=None,
                )
                
                FastLanguageModel.for_inference(self.model)
                self._loaded = True
                self._device = "cuda"  # Unsloth always uses CUDA
                logger.info("✅ Model loaded with Unsloth")
                return
                
            except ImportError:
                logger.info("Unsloth not available, falling back to transformers")
            
            # Fallback to transformers
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            
            logger.info(f"Loading model with transformers from {model_path}")
            
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            
            # Ensure pad token is set
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Determine device
            if self.config.device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                device = self.config.device
            
            if device == "cuda":
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    torch_dtype=torch.float16,
                    device_map="auto",
                )
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    torch_dtype=torch.float32,
                )
                self.model = self.model.to(device)
            
            self._device = device
            self.model.eval()
            self._loaded = True
            logger.info(f"✅ Model loaded with transformers on {device}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self._loaded = False
    
    def extract(self, markdown_content: str, meta_tags: dict) -> Optional[ExtractionResult]:
        """Extract article data using the ML model."""
        self._load_model()
        
        if not self._loaded or self.model is None:
            return None
        
        try:
            import torch
            
            # Build the prompt
            system_prompt = """You are a JSON extraction engine. Extract article metadata from the provided content and output ONLY valid JSON.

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

            # Format metadata
            metadata_lines = ["METADATA:"]
            key_map = {
                "og:title": "Title", "og:description": "Description",
                "og:image": "Image", "og:url": "URL", "og:site_name": "Source",
                "article:published_time": "Date"
            }
            for key, label in key_map.items():
                if key in meta_tags and meta_tags[key]:
                    metadata_lines.append(f"- {label}: {str(meta_tags[key])[:200]}")
            
            metadata_section = "\n".join(metadata_lines)
            
            user_content = f"""Extract article metadata from this content:

{metadata_section}

CONTENT:
{markdown_content[:self.config.max_content_length]}"""

            # Build ChatML messages
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ]
            
            # Apply chat template
            if hasattr(self.tokenizer, 'apply_chat_template'):
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
            else:
                # Manual ChatML format
                prompt = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n"
            
            # Force JSON start
            prompt += "{"
            
            # Tokenize
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=2048
            )
            
            # Move to device
            device = getattr(self, '_device', None) or (self.model.device if hasattr(self.model, 'device') else 'cpu')
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.config.max_new_tokens,
                    temperature=self.config.temperature,
                    do_sample=self.config.temperature > 0,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            
            # Decode
            generated = outputs[0][inputs['input_ids'].shape[1]:]
            response = self.tokenizer.decode(generated, skip_special_tokens=True)
            
            # Parse JSON (we forced it to start with {)
            json_str = "{" + response
            
            # Find the closing brace
            brace_count = 0
            end_idx = 0
            for i, char in enumerate(json_str):
                if char == '{':
                    brace_count += 1
                elif char == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        end_idx = i + 1
                        break
            
            if end_idx > 0:
                json_str = json_str[:end_idx]
            
            # Parse
            try:
                data = json.loads(json_str)
            except json.JSONDecodeError:
                # Try to fix common issues
                json_str = json_str.replace("'", '"')
                json_str = re.sub(r',\s*}', '}', json_str)
                try:
                    data = json.loads(json_str)
                except:
                    logger.warning(f"Failed to parse model output: {json_str[:200]}")
                    return ExtractionResult(
                        extraction_method="model_failed",
                        extraction_path=3,
                        confidence=0.0,
                        raw_model_output=response[:500]
                    )
            
            return ExtractionResult(
                title=data.get('title'),
                date=data.get('date'),
                description=data.get('description'),
                image_url=data.get('image_url'),
                source_name=data.get('source_name'),
                article_url=data.get('article_url'),
                extraction_method="model",
                extraction_path=3,
                confidence=0.75,
                raw_model_output=json_str
            )
            
        except Exception as e:
            logger.error(f"Model extraction failed: {e}")
            return None


# =============================================================================
# MAIN EXTRACTOR CLASS
# =============================================================================

class HTMLExtractor:
    """
    Main extraction engine implementing the Hybrid Fast-Path strategy.
    
    Extraction paths (in priority order):
        0. XML/RSS feeds
        1. JSON-LD structured data
        2. OpenGraph/Twitter meta tags
        3. ML model fallback
    """
    
    def __init__(self, config: Optional[ExtractionConfig] = None):
        self.config = config or ExtractionConfig()
        self._model_extractor = None
    
    @property
    def model_extractor(self) -> QwenExtractor:
        """Lazy-load model extractor."""
        if self._model_extractor is None:
            self._model_extractor = QwenExtractor(self.config)
        return self._model_extractor
    
    def extract(self, raw_html: str) -> ExtractionResult:
        """
        Extract article data from raw HTML.
        
        Args:
            raw_html: Raw HTML string
        
        Returns:
            ExtractionResult with extracted data and metadata
        """
        # Preprocess
        markdown, meta_tags, json_ld = preprocess_html(
            raw_html, 
            max_length=self.config.max_content_length
        )
        
        if self.config.use_fast_path:
            # Path 0: XML/RSS
            if meta_tags.get('_is_feed'):
                result = extract_from_meta_tags(meta_tags)
                if result and result.is_complete():
                    logger.info("✅ Extracted via Path 0 (XML/RSS)")
                    return result
            
            # Path 1: JSON-LD
            if json_ld:
                result = extract_from_json_ld(json_ld)
                if result and result.is_complete():
                    logger.info("✅ Extracted via Path 1 (JSON-LD)")
                    return result
            
            # Path 2: Meta Tags
            result = extract_from_meta_tags(meta_tags)
            if result and result.is_complete():
                logger.info("✅ Extracted via Path 2 (Meta Tags)")
                return result
        
        # Path 3: ML Model
        if self.config.use_model_fallback:
            logger.info("⏳ Falling back to Path 3 (ML Model)...")
            result = self.model_extractor.extract(markdown, meta_tags)
            
            if result and result.title:
                logger.info("✅ Extracted via Path 3 (ML Model)")
                return result
        
        # Partial fallback - return whatever meta tags we have
        if meta_tags:
            logger.warning("⚠️ Using partial meta tag extraction")
            return ExtractionResult(
                title=meta_tags.get('og:title') or meta_tags.get('twitter:title'),
                date=meta_tags.get('article:published_time'),
                description=meta_tags.get('og:description') or meta_tags.get('description'),
                image_url=meta_tags.get('og:image'),
                source_name=meta_tags.get('og:site_name'),
                article_url=meta_tags.get('og:url'),
                extraction_method="partial_metadata",
                extraction_path=-1,
                confidence=0.5
            )
        
        # Complete failure
        return ExtractionResult(
            extraction_method="failed",
            extraction_path=-1,
            confidence=0.0
        )
    
    def extract_batch(self, html_files: list[str]) -> list[ExtractionResult]:
        """Extract from multiple HTML strings."""
        return [self.extract(html) for html in html_files]


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def extract_fast(raw_html: str) -> ExtractionResult:
    """
    Fast extraction using only structured data (no ML model).
    
    Use this for maximum speed when you don't need ML fallback.
    """
    config = ExtractionConfig(use_model_fallback=False)
    extractor = HTMLExtractor(config)
    return extractor.extract(raw_html)


def extract_full(raw_html: str, model_path: str = "./model_output/final") -> ExtractionResult:
    """
    Full extraction with ML model fallback.
    """
    config = ExtractionConfig(model_path=model_path)
    extractor = HTMLExtractor(config)
    return extractor.extract(raw_html)


# =============================================================================
# CLI
# =============================================================================

def main():
    """Command-line interface for extraction."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Extract article data from HTML")
    parser.add_argument("input", help="HTML file or directory")
    parser.add_argument("--model", default="./model_output/final", help="Model path")
    parser.add_argument("--fast", action="store_true", help="Fast-path only (no ML)")
    parser.add_argument("--output", "-o", help="Output JSON file")
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    
    if input_path.is_file():
        files = [input_path]
    else:
        files = list(input_path.glob("*.html"))
    
    config = ExtractionConfig(
        model_path=args.model,
        use_model_fallback=not args.fast
    )
    extractor = HTMLExtractor(config)
    
    results = []
    
    for f in files:
        html = f.read_text(encoding='utf-8', errors='ignore')
        result = extractor.extract(html)
        
        result_dict = result.to_dict()
        result_dict['_file'] = str(f.name)
        results.append(result_dict)
        
        print(f"\n{'='*60}")
        print(f"File: {f.name}")
        print(f"Method: {result.extraction_method} (Path {result.extraction_path})")
        print(f"Title: {result.title}")
        print(f"Date: {result.date}")
    
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n✅ Results saved to {args.output}")


if __name__ == "__main__":
    main()
