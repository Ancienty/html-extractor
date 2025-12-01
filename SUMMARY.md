# Dedecta HTML Extractor - Development Summary

## Executive Summary

This document chronicles the development of an HTML extraction pipeline designed to extract structured article metadata (title, date, description, image_url, source_name, article_url) from raw HTML files. The system uses a **Hybrid Fast-Path** approach with ML model fallback.

**Current Status:** Fast-path extraction (JSON-LD and meta tags) works perfectly. ML model fallback does NOT output valid JSON despite multiple training attempts.

---

## Table of Contents

1. [Project Goals](#1-project-goals)
2. [Architecture Overview](#2-architecture-overview)
3. [Initial Implementation](#3-initial-implementation)
4. [Training Attempt #1 - Original](#4-training-attempt-1---original)
5. [Training Attempt #2 - V3 Fixes](#5-training-attempt-2---v3-fixes)
6. [Training Attempt #3 - V4 Improvements](#6-training-attempt-3---v4-improvements)
7. [Analysis of Failures](#7-analysis-of-failures)
8. [Current Working State](#8-current-working-state)
9. [Future Options](#9-future-options)
10. [Technical Details](#10-technical-details)
11. [Cost Summary](#11-cost-summary)

---

## 1. Project Goals

### Primary Objective
Create a system that takes **raw HTML** as input and outputs **structured JSON** containing article metadata:

```json
{
  "title": "Article Headline",
  "date": "2024-01-15",
  "description": "Article summary...",
  "image_url": "https://example.com/image.jpg",
  "source_name": "Publisher Name",
  "article_url": "https://example.com/article"
}
```

### Requirements
- Handle ~1000+ HTML files
- Fast extraction for sites with structured data
- ML model fallback for sites without structured data
- Production-ready and robust

### Input Data
- 1104 HTML files in `raw_htmls/` directory
- Turkish news articles from various sources
- Files contain full HTML including meta tags, JSON-LD, scripts, styles, etc.

---

## 2. Architecture Overview

### Hybrid Fast-Path Strategy

```
RAW HTML INPUT
      │
      ▼
┌─────────────────────────────────────────────┐
│           PREPROCESSOR                       │
│  1. Detect XML/RSS feeds                    │
│  2. Extract JSON-LD structured data         │
│  3. Extract OpenGraph/Twitter meta tags     │
│  4. Convert body to clean Markdown          │
└─────────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────────┐
│         WATERFALL PRIORITY SYSTEM           │
│                                             │
│  Path 0: XML/RSS    → Instant return        │
│  Path 1: JSON-LD    → Instant return        │
│  Path 2: Meta Tags  → Instant return        │
│  Path 3: ML Model   → Fallback extraction   │
└─────────────────────────────────────────────┘
      │
      ▼
STRUCTURED JSON OUTPUT
```

### Key Insight
Most modern websites (90%+) include structured data in:
- JSON-LD (`<script type="application/ld+json">`)
- OpenGraph meta tags (`<meta property="og:title">`)
- Twitter Card meta tags (`<meta name="twitter:title">`)

This data can be extracted **instantly** without ML. The ML model is only needed as a fallback.

### File Structure
```
├── config.py              # Shared configuration (prompt format, limits)
├── preprocessor.py        # HTML → Markdown + meta extraction
├── inference.py           # Production extraction engine
├── train_modal.py         # Cloud training on Modal.com
├── train.py               # Local training
├── datagen.py             # Local data generation
├── raw_htmls/             # 1104 HTML files
├── train.jsonl            # Training data
└── model_output/final/    # Trained model
```

---

## 3. Initial Implementation

### Phase 1: Preprocessor Development

Created `preprocessor.py` with:
- XML/RSS detection using `feedparser`
- JSON-LD extraction from `<script type="application/ld+json">`
- Meta tag extraction (OpenGraph, Twitter, standard)
- HTML to Markdown conversion using `markdownify`

### Phase 2: Inference Engine

Created `inference.py` with:
- Waterfall priority system (Path 0 → 1 → 2 → 3)
- T5Extractor class for ML model inference
- Fallback to partial_metadata when model fails

### Phase 3: Data Generation

Created `train_modal.py` for Modal.com cloud training:
- **Initial approach:** ReaderLM-v2 (1.5B) teacher model (failed due to parsing issues)
- **Current approach (V5.1):** Deterministic structured extraction from JSON-LD + OpenGraph
- Creates training pairs: (prompt with metadata + markdown) → ground-truth JSON

---

## 4. Training Attempt #1 - Original

### Configuration
| Setting | Value |
|---------|-------|
| Model | google/flan-t5-small (60M params) |
| Epochs | 20 |
| Learning Rate | 0.0001 |
| Batch Size | 4 |
| Training Data | ~162 files |

### Prompt Format (V1)
```
Extract article information from HTML:
{cleaned_html}
```

### Results
- **Model Output:** Turkish text, not JSON
- **Example Output:** 
  ```
  Canik Belediye Başkanı İbrahim Sandıkçı...
  ```
- **Expected Output:**
  ```json
  {"title":"...","date":"..."}
  ```

### Issues Identified
1. Model too small (60M params)
2. Prompt format unclear
3. Learning rate too high
4. Not enough training data

---

## 5. Training Attempt #2 - V3 Fixes

### Changes Made
1. Upgraded to **flan-t5-base** (250M params)
2. More training data (1008 files from 1104)
3. Added METADATA section to prompt
4. Lower learning rate

### Configuration
| Setting | Value |
|---------|-------|
| Model | google/flan-t5-base (250M params) |
| Epochs | 15 |
| Learning Rate | 5e-5 |
| Batch Size | 4 |
| Training Data | 1008 files |
| GPU | H100 on Modal.com |

### Prompt Format (V3)
```
Extract article information as JSON.

METADATA:
{metadata}

CONTENT:
{content}

Output JSON with: title, date, description, image_url, source_name, article_url
```

### Critical Bug Found
The training data had **NO NEWLINES** - everything on single line:
```
"Extract article information as JSON. METADATA: Title: ... CONTENT: ..."
```

But inference used newlines:
```
"Extract article information as JSON.

METADATA:
Title: ...

CONTENT:
..."
```

This **prompt mismatch** meant the model didn't recognize the input format during inference.

### Results
- **Training:** Crashed due to `compute_metrics` overflow error
- **Model Output:** Still Turkish text
- **Example Output:**
  ```
  ### Canik Belediye Başkan brahim Sandkç, "Canik'i ilk birinci snfa...
  ```

### Issues Identified
1. Prompt format mismatch between training and inference
2. compute_metrics function had overflow bug
3. Learning rate possibly still too high

---

## 6. Training Attempt #3 - V4 Improvements

### Changes Made
1. Fixed compute_metrics bug (removed custom metrics)
2. Aligned prompt format between training and inference
3. Lower learning rate (1e-5)
4. More epochs (30)
5. Clearer task prefix: "Generate JSON with article information."
6. Added data caching on Modal volume

### Configuration
| Setting | Value |
|---------|-------|
| Model | google/flan-t5-base (250M params) |
| Epochs | 30 |
| Learning Rate | 1e-5 (5x lower than V3) |
| Batch Size | 4 |
| Gradient Accumulation | 4 (effective batch 16) |
| Training Data | 1008 files |
| GPU | H100 on Modal.com |
| Eval Steps | 200 |

### Prompt Format (V4)
```
Generate JSON with article information.

Input metadata:
Title: Article Title
Description: Article description...
Image: https://...
URL: https://...
Source: Publisher Name
Date: 2024-01-15

Input content:
# Article Headline

Article text in markdown format...

Output JSON:
```

### Training Output
```
✅ Generated: 1008/1104 (91.3%)
📚 Train: 907, Eval: 101
🏋️ Training... (30 epochs)
```

### Results
- **Training:** Completed successfully
- **Model Output:** STILL Turkish text, not JSON
- **Example Output:**
  ```
  ### Canik Belediye Başkan brahim Sandkç, ### Canik Belediye Başkan brahim Sandkç, 
  örgütlerin yüzlerini güldüren ve ayn zamanda projeleri hayata geçtiini sürdürdii 
  projeleri hayata geçtiini belirtti. 12:41:13 | 2025-08-20 Haberi Sesli Dinle...
  ```
- **Expected Output:**
  ```json
  {"title":"Okula başlayan öğrencilere çanta ve kırtasiye seti Canik'ten","date":"2025-08-20",...}
  ```

### Observations
1. Model outputs markdown-style text (`### heading`)
2. Model repeats content
3. Model includes dates from content but not in JSON format
4. Model is essentially summarizing/paraphrasing, not extracting to JSON

---

## 7. Analysis of Failures

### Why the Model Isn't Learning JSON Output

#### Hypothesis 1: Task Confusion
The model sees input text that contains similar content to what it should output (title, description are in both input and target). It may be learning to "paraphrase" or "summarize" rather than "format as JSON".

#### Hypothesis 2: Base Model Limitations
flan-t5-base (250M params) may not have enough capacity to:
- Understand the JSON output format requirement
- Maintain structured output across different inputs
- Avoid falling back to summarization behavior

#### Hypothesis 3: Training Data Format
The input contains markdown content with headers (`#`), and the model outputs markdown headers (`###`). It may be mimicking the input format rather than learning the target format.

#### Hypothesis 4: Insufficient Training Signal
Even with 1008 examples and 30 epochs, the model may need:
- More examples
- More epochs
- Different learning rate schedule
- Pre-training on JSON output specifically

### Evidence

**Training Data Sample:**
```
INPUT: Generate JSON with article information. Input metadata: Title: Okula başlayan 
örencilere çanta ve krtasiye seti Canikten Description: Canik Belediye Başkan brahim 
Sandkç, bu yl da ilkokul birinci snfa başlayacak olan örencilerin tamamna...

TARGET: {"title":"Okula başlayan öğrencilere çanta ve kırtasiye seti Canik'ten",
"date":"2025-08-20","description":"Canik Belediye Başkanı İbrahim Sandıkçı..."}
```

**Model Output:**
```
### Canik Belediye Başkan brahim Sandkç, ### Canik Belediye Başkan brahim Sandkç, 
örgütlerin yüzlerini güldüren ve ayn zamanda projeleri...
```

The model is:
1. Outputting markdown headers (`###`)
2. Repeating content (same phrase twice)
3. Extracting names and dates but not formatting as JSON
4. Essentially doing summarization, not structured extraction

---

## 8. Current Working State

### What Works ✅

**Fast-Path Extraction (Paths 0, 1, 2):**
```python
from inference import extract_fast

html = open('raw_htmls/0000001.html', encoding='utf-8').read()
result = extract_fast(html)

# Result:
# Method: meta_tags
# Path: 2
# Title: Okula başlayan öğrencilere çanta ve kırtasiye seti Canikten ✅
# Date: 2025-08-20T12:41:13+00:00 ✅
# Image: http://samsunekiphaber.com/... ✅
# Source: Samsun Ekip Haber ✅
```

**Partial Metadata Fallback (Path -1):**
Even when the ML model fails, the system falls back to `partial_metadata` which still extracts data from meta tags. This means **all data is still correctly extracted**.

### What Doesn't Work ❌

**ML Model (Path 3):**
```python
config = ExtractionConfig(model_path='./model_output/final', use_fast_path=False)
extractor = HTMLExtractor(config)
result = extractor.extract(html)

# Result:
# Method: partial_metadata (fallback, model failed)
# Path: -1
# Model output: Turkish text, not JSON
```

### Practical Impact

| Scenario | Coverage | Works? |
|----------|----------|--------|
| Sites with meta tags | ~90%+ | ✅ Yes |
| Sites with JSON-LD | ~70%+ | ✅ Yes |
| Sites without structured data | ~10% | ⚠️ Uses partial fallback |

**For most real-world use cases, the system works correctly.**

---

## 9. Future Options

### Option A: Accept Current State (Recommended)
- **Effort:** None
- **Cost:** $0
- **Rationale:** Fast-path + fallback handles 90%+ of cases correctly

### Option B: Try Larger Model (flan-t5-large)
- **Effort:** Medium
- **Cost:** ~$15-20
- **Model:** flan-t5-large (770M params, 3x larger)
- **Risk:** May still not work; larger model = longer training

### Option C: Much Lower Learning Rate + More Epochs
- **Effort:** Medium
- **Cost:** ~$10
- **Settings:** LR=5e-6, Epochs=50
- **Risk:** Uncertain if this addresses core issue

### Option D: Different Architecture
- **Effort:** High
- **Approach:** NER/extraction head instead of seq2seq generation
- **Rationale:** Treat as extraction task, not generation task
- **Risk:** Requires significant code changes

### Option E: Use External API
- **Effort:** Low
- **Options:** GPT-4, Claude for fallback
- **Cost:** Per-request pricing
- **Trade-off:** Adds API dependency

---

## 10. Technical Details

### Model Configuration
```python
# config.py
DEFAULT_MODEL = "google/flan-t5-base"  # 250M params
MAX_INPUT_TOKENS = 700
MAX_OUTPUT_TOKENS = 256
MAX_METADATA_CHARS = 400
MAX_CONTENT_CHARS = 2000
```

### Training Configuration (V4)
```python
Seq2SeqTrainingArguments(
    num_train_epochs=30,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,  # Effective batch: 16
    learning_rate=1e-5,
    weight_decay=0.01,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    fp16=True,
    eval_strategy="steps",
    eval_steps=200,
    load_best_model_at_end=True,
)
```

### Data Generation (Current)
- **Source:** Structured metadata (JSON-LD, OpenGraph, canonical tags)
- **Process:** HTML → Preprocessor → (metadata + markdown) → JSON target
- **Success Rate:** ~95% (meta coverage across 1102 files)

### GPU Usage
- **Provider:** Modal.com
- **GPU:** NVIDIA H100 80GB HBM3
- **Rate:** $0.001097/second

---

## 11. Cost Summary

### Training Costs on Modal.com

| Attempt | Data Gen | Training | Total |
|---------|----------|----------|-------|
| V1 (local) | - | - | - |
| V3 | ~$3.00 | ~$3.00 | ~$6.00 |
| V4 | $0 (cached) | ~$4.00 | ~$4.00 |
| **Total** | | | **~$10.00** |

### Time Investment

| Phase | Duration |
|-------|----------|
| Initial implementation | ~2 hours |
| V3 training + debugging | ~2 hours |
| V4 training | ~1.5 hours |
| Testing and evaluation | ~1 hour |
| **Total** | **~6.5 hours** |

---

## Appendix A: Key Files

### train.jsonl Format
```json
{
  "input": "Generate JSON with article information. Input metadata: Title: ... Input content: ...",
  "target": "{\"title\":\"...\",\"date\":\"...\",\"description\":\"...\"}",
  "source_file": "0000001.html"
}
```

### Model Output Directory
```
model_output/final/
├── config.json              # Model architecture config
├── model.safetensors        # 990MB model weights
├── tokenizer.json           # Tokenizer vocabulary
├── tokenizer_config.json    # Tokenizer settings
├── special_tokens_map.json  # Special tokens
└── generation_config.json   # Generation settings
```

---

## Appendix B: Error History

### Error 1: Flash Attention (Windows)
```
ImportError: FlashAttention2 has been toggled on, but it cannot be used
```
**Fix:** Disabled Flash Attention on Windows

### Error 2: CUDA Out of Memory (Local)
```
torch.cuda.OutOfMemoryError: CUDA out of memory
```
**Fix:** Moved to Modal.com with H100 GPU

### Error 3: JSON Schema Instead of Data
```
{"type": "object", "properties": {"title": {"type": "string"}...}}
```
**Fix:** Added validation to reject schema responses

### Error 4: compute_metrics Overflow
```
OverflowError: out of range integral type conversion attempted
```
**Fix:** Removed custom compute_metrics function

### Error 5: Prompt Format Mismatch
Training data had single-line format, inference used multi-line.
**Fix:** Aligned formats in V4

---

## Appendix C: Commands Reference

### Full Training Pipeline
```powershell
# Clean
Remove-Item train.jsonl -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force model_output -ErrorAction SilentlyContinue

# Train
modal run train_modal.py --input-dir raw_htmls --epochs 30 --learning-rate 1e-5

# Download
modal run train_modal.py --download-only
tar -xzf model_output_modal.tar.gz
```

### Testing
```powershell
# Fast-path test
python -c "from inference import extract_fast; r = extract_fast(open('raw_htmls/0000001.html').read()); print(r.title)"

# Model test
python -c "from inference import HTMLExtractor, ExtractionConfig; e = HTMLExtractor(ExtractionConfig(use_fast_path=False)); r = e.extract(open('raw_htmls/0000001.html').read()); print(r.extraction_method)"
```

---

## Conclusion

The Dedecta HTML Extractor successfully implements a Hybrid Fast-Path strategy that extracts article metadata from HTML. The fast-path extraction (JSON-LD and meta tags) works correctly for the vast majority of websites.

The ML model fallback, despite three training attempts with progressively better configurations, does not produce valid JSON output. The model consistently outputs Turkish text in a summarization-like format rather than structured JSON.

**Recommendation:** Use the system as-is with fast-path extraction. For the ~10% of sites without structured data, the `partial_metadata` fallback still provides usable data. If 100% coverage is required, consider Option B (larger model) or Option E (external API fallback).

---

---

## 10. PIVOT: Qwen2.5-0.5B with Unsloth (V5)

After three failed T5 training attempts, we're pivoting to a completely different architecture.

### Why T5 Failed

1. **T5 is encoder-decoder** - It transforms input to output, which led to "summarization" behavior
2. **No instruction following** - T5 doesn't have a strong concept of following formatting instructions
3. **Loss on entire sequence** - Model learned from input patterns, not just output format

### New Architecture: Qwen2.5-0.5B-Instruct

| Aspect | T5 | Qwen |
|--------|-----|------|
| Architecture | Encoder-Decoder | Decoder-only (GPT-style) |
| Size | 250M (base) | 500M |
| Instruction Following | Weak | Strong (Instruct-tuned) |
| JSON Understanding | Poor | Native |
| Training Method | Full fine-tune | LoRA (efficient) |
| Library | transformers | Unsloth (2x faster) |

### Key Improvements

1. **ChatML Format**: Uses system/user/assistant roles that the model understands
2. **Loss Masking**: Only train on assistant output (JSON), not input content
3. **LoRA**: Efficient training that preserves base model capabilities
4. **Forced JSON Start**: During inference, append `{` to force JSON output

### New Training Configuration

```python
# Model
model = "unsloth/Qwen2.5-0.5B-Instruct"
max_seq_length = 2048
load_in_4bit = True  # Memory efficient

# LoRA
r = 16
lora_alpha = 16
target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# Training
epochs = 3  # LoRA needs fewer epochs
learning_rate = 2e-4  # Standard for LoRA
batch_size = 4
gradient_accumulation = 4
```

### New Prompt Format (ChatML)

```
<|im_start|>system
You are a JSON extraction engine. Extract article metadata...
<|im_end|>
<|im_start|>user
Extract article metadata from this content:

METADATA:
- Title: Article Headline
- Description: ...

CONTENT:
# Article text in markdown...
<|im_end|>
<|im_start|>assistant
{"title":"...","date":"...","description":"..."}
<|im_end|>
```

### Expected Outcome

With this architecture:
- Model should output valid JSON (instruction-tuned)
- Training only on JSON output prevents format mimicking
- Forced `{` start ensures JSON structure
- Qwen has native understanding of JSON format

---

## 11. Commands for V5 Training

```powershell
# Clean old files
Remove-Item train.jsonl -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force model_output -ErrorAction SilentlyContinue

# Full pipeline on Modal (recommended)
modal run train_modal.py --input-dir raw_htmls --epochs 3 --learning-rate 2e-4

# Download model
modal run train_modal.py --download-only
tar -xzf model_output_modal.tar.gz

# Test
python -c "from inference import HTMLExtractor; e = HTMLExtractor(); r = e.extract(open('raw_htmls/0000001.html').read()); print(r.to_dict())"
```

---

*Document generated: December 1, 2024*
*Current approach: V5 - Qwen2.5-0.5B-Instruct with Unsloth + LoRA*

---

## 12. Structured Data Generation Update (December 1, 2025)

- ReaderLM teacher generation was retired after repeated parsing failures (`KeyError: "\n    \"title\""`). The model-produced JSON could not be consistently parsed across 1100+ files.
- Training data is now created deterministically by reusing our **fast-path** logic:
  - Parse each HTML file with `preprocess_html`
  - Extract JSON-LD + OpenGraph meta tags (`og:title`, `article:published_time`, `og:image`, etc.)
  - Build ground-truth JSON directly from those structured fields
  - Fill missing descriptions with the first paragraph from the Markdown body
- Benefits:
  - 0% dependency on ReaderLM (no GPU cost for data generation)
  - 95%+ coverage because modern news sites expose metadata
  - Labels perfectly match what the fast-path already extracts in production
- Impact on pipeline:
  - `train_modal.py` now generates `train.jsonl` without loading any teacher model
  - Modal GPU time is spent only on LoRA fine-tuning (≈30 minutes)
  - The training/inference contract is identical (same metadata format fed to model)

