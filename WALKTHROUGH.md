# HTML Extractor - Technical Walkthrough

## Overview

The HTML Extractor uses a **Hybrid Fast-Path** architecture to extract article metadata from raw HTML. It prioritizes structured data extraction (instant) over ML inference (fallback).

## Architecture

```
                     RAW HTML INPUT
                           │
                           ▼
              ┌────────────────────────┐
              │     PREPROCESSOR       │
              │  • Detect XML/RSS      │
              │  • Extract JSON-LD     │
              │  • Extract Meta Tags   │
              │  • Convert to Markdown │
              └────────────────────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │   WATERFALL PRIORITY   │
              │                        │
              │  Path 0: XML/RSS ────► │──► Instant Return
              │  Path 1: JSON-LD ────► │──► Instant Return  
              │  Path 2: Meta Tags ──► │──► Instant Return
              │  Path 3: ML Model ───► │──► Fallback
              └────────────────────────┘
                           │
                           ▼
                   JSON OUTPUT
```

## Extraction Paths

| Path | Source | Speed | Confidence |
|------|--------|-------|------------|
| 0 | XML/RSS Feed | ~0.001s | 90% |
| 1 | JSON-LD | ~0.005s | 95% |
| 2 | OpenGraph/Twitter Meta | ~0.005s | 85% |
| 3 | Qwen ML Model | ~0.5-2s | 75% |

## Output Schema

```json
{
    "title": "Article Headline",
    "date": "2024-01-15T12:00:00Z",
    "description": "Brief article summary...",
    "image_url": "https://example.com/image.jpg",
    "source_name": "Publisher Name",
    "article_url": "https://example.com/article",
    "_meta": {
        "method": "json_ld",
        "path": 1,
        "confidence": 0.95
    }
}
```

---

## Components

### 1. Preprocessor (`preprocessor.py`)

Transforms raw HTML into structured data:

```python
markdown, meta_tags, json_ld = preprocess_html(raw_html)
```

**Features:**
- XML/RSS detection and parsing
- JSON-LD extraction from `<script type="application/ld+json">`
- OpenGraph meta tag extraction (`og:title`, `og:description`, etc.)
- Twitter Card extraction (`twitter:title`, etc.)
- HTML to Markdown conversion (via `markdownify`)
- Content truncation for model input limits

### 2. Inference Engine (`inference.py`)

Main extraction orchestrator:

```python
from inference import HTMLExtractor, extract_fast

# Full extraction with ML fallback
extractor = HTMLExtractor()
result = extractor.extract(html_content)

# Fast-path only (no ML)
result = extract_fast(html_content)
```

**Classes:**
- `ExtractionConfig`: Configuration dataclass
- `ExtractionResult`: Result dataclass with metadata
- `QwenExtractor`: ML model wrapper
- `HTMLExtractor`: Main orchestrator

### 3. Model Training (`train_modal.py`, `train.py`)

LoRA fine-tuning of Qwen2.5-0.5B-Instruct:

**Architecture:**
- Base: `unsloth/Qwen2.5-0.5B-Instruct`
- Method: LoRA (r=16, α=16)
- Format: ChatML
- Loss: Only on assistant output (JSON)

**Training Configuration:**
```python
epochs = 3
learning_rate = 2e-4
batch_size = 4 × 4 = 16 effective
quantization = 4-bit (training), 16-bit (saved)
```

### 4. Data Generation (`datagen.py`, `train_modal.py`)

Deterministic structured extraction (no teacher model):

```
HTML → Preprocessor → (JSON-LD + OpenGraph meta) → JSON target
                                      ↓
                         ChatML Training Example:
                         System: "Extract JSON..."
                         User: [metadata + markdown]
                         Assistant: {"title":"...",...}
```

---

## File Structure

```
├── config.py              # Prompts, constants, utilities
├── preprocessor.py        # HTML → Markdown + metadata
├── inference.py           # Production extraction engine
├── train_modal.py         # Cloud training (Modal.com)
├── train.py               # Local training
├── datagen.py             # Local data generation
├── requirements.txt       # Dependencies
├── installation.md        # Setup guide
├── SUMMARY.md             # Development history
└── WALKTHROUGH.md         # This file
```

---

## Usage Examples

### Fast-Path Extraction

```python
from inference import extract_fast

html = open('article.html').read()
result = extract_fast(html)

print(f"Title: {result.title}")
print(f"Date: {result.date}")
print(f"Method: {result.extraction_method}")  # e.g., "meta_tags"
```

### Full Extraction with ML

```python
from inference import HTMLExtractor, ExtractionConfig

config = ExtractionConfig(
    model_path="./model_output/final",
    device="cuda"
)
extractor = HTMLExtractor(config)

result = extractor.extract(html)

if result.extraction_path == 3:
    print("Used ML model")
else:
    print(f"Used fast-path: {result.extraction_method}")
```

### Batch Processing

```python
from inference import HTMLExtractor
from pathlib import Path

extractor = HTMLExtractor()
results = []

for html_file in Path("articles/").glob("*.html"):
    html = html_file.read_text()
    result = extractor.extract(html)
    results.append({
        "file": html_file.name,
        **result.to_dict()
    })
```

---

## Training Pipeline

### Full Pipeline (Modal.com)

```bash
# Run everything
modal run train_modal.py --input-dir raw_htmls --epochs 3

# Download model
modal run train_modal.py --download-only
tar -xzf model_output_modal.tar.gz
```

### Step-by-Step (Local)

```bash
# 1. Generate training data
python datagen.py --input-dir raw_htmls --output train.jsonl

# 2. Train model
python train.py --data train.jsonl --epochs 3 --output ./model_output

# 3. Test
python inference.py raw_htmls/0000001.html
```

---

## Performance

| Scenario | Method | Latency | Coverage |
|----------|--------|---------|----------|
| JSON-LD present | Fast-path | ~5ms | ~70% |
| Meta tags only | Fast-path | ~5ms | ~90%+ |
| No structured data | ML Model | ~500ms-2s | ~10% |

---

## Model Evolution

| Version | Model | Issue | Status |
|---------|-------|-------|--------|
| V1 | flan-t5-small | Too small | ❌ |
| V2 | flan-t5-small | Bad data | ❌ |
| V3 | flan-t5-base | Prompt mismatch | ❌ |
| V4 | flan-t5-base | Summarization | ❌ |
| **V5** | **Qwen2.5-0.5B** | **LoRA + ChatML** | **Current** |

Key insight: T5 (encoder-decoder) tends to summarize. Qwen (decoder-only, instruction-tuned) follows JSON format instructions better.
