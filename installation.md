# Installation Guide - HTML Extractor

## Architecture Overview

This project uses a **Hybrid Fast-Path** strategy:
1. **Fast-Path (90%+ of cases)**: Instant extraction from JSON-LD and meta tags
2. **ML Fallback**: Qwen2.5-0.5B-Instruct for sites without structured data

## Quick Start

### Option A: Fast-Path Only (No GPU Required)

If you only need fast-path extraction (works for most sites):

```bash
# Install core dependencies
pip install beautifulsoup4 lxml markdownify feedparser pydantic

# Test
python -c "from inference import extract_fast; print(extract_fast(open('raw_htmls/0000001.html').read()).to_dict())"
```

### Option B: Full Pipeline (GPU Required)

For ML model training and inference:

```bash
# 1. Install PyTorch with CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 2. Install ML dependencies
pip install transformers datasets accelerate peft trl bitsandbytes

# 3. Install HTML processing
pip install beautifulsoup4 lxml markdownify feedparser pydantic tqdm

# 4. (Linux only) Install Unsloth for fast training
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"

# 5. Verify CUDA
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
```

---

## Training Pipeline

### Recommended: Modal.com (Cloud GPU)

Modal.com provides serverless GPUs - you only pay for what you use (~$3-5 for full training).

```bash
# 1. Install Modal CLI
pip install modal

# 2. Authenticate
modal setup

# 3. Run full pipeline (data generation + training)
modal run train_modal.py --input-dir raw_htmls --epochs 3

# 4. Download trained model
modal run train_modal.py --download-only

# 5. Extract model
tar -xzf model_output_modal.tar.gz
```

### Alternative: Local Training (Linux/WSL with GPU)

```bash
# 1. Generate training data (requires 8GB+ VRAM)
python datagen.py --input-dir raw_htmls --output train.jsonl

# 2. Train model
python train.py --data train.jsonl --epochs 3

# Model saved to: ./model_output/final/
```

---

## Inference Usage

### Python API

```python
from inference import HTMLExtractor, extract_fast, ExtractionConfig

# Fast-path only (no ML, instant)
result = extract_fast(html_content)
print(result.title, result.date)

# Full extraction with ML fallback
extractor = HTMLExtractor()
result = extractor.extract(html_content)
print(result.to_dict())

# Custom configuration
config = ExtractionConfig(
    model_path="./model_output/final",
    use_fast_path=True,
    use_model_fallback=True,
    device="cuda"  # or "cpu"
)
extractor = HTMLExtractor(config)
```

### Command Line

```bash
# Single file
python inference.py raw_htmls/0000001.html

# Directory
python inference.py raw_htmls/ --output results.json

# Fast-path only
python inference.py raw_htmls/ --fast
```

---

## Directory Structure

```
├── config.py              # Configuration and prompt templates
├── preprocessor.py        # HTML → Markdown + metadata extraction
├── inference.py           # Production extraction engine
├── train_modal.py         # Cloud training script (Modal.com)
├── train.py               # Local training script
├── datagen.py             # Local data generation
├── raw_htmls/             # Input HTML files
├── train.jsonl            # Generated training data
├── model_output/
│   └── final/             # Trained model files
└── SUMMARY.md             # Development history
```

---

## Troubleshooting

### "CUDA not available"

```bash
# Check PyTorch CUDA
python -c "import torch; print(torch.cuda.is_available())"

# If False, reinstall PyTorch with CUDA:
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### "Model not found"

```bash
# Check model exists
ls model_output/final/

# If missing, download from Modal:
modal run train_modal.py --download-only
tar -xzf model_output_modal.tar.gz
```

### "Unsloth not available" (Windows)

Unsloth requires Linux. Options:
1. **Use Modal.com** (recommended) - runs training in cloud
2. **Use WSL** - Windows Subsystem for Linux
3. **Use transformers fallback** - `python train.py --no-unsloth`

### "CUDA out of memory"

```bash
# Reduce batch size
python train.py --batch-size 1

# Or use Modal.com with H100 GPU
modal run train_modal.py --input-dir raw_htmls
```

---

## Model Details

| Setting | Value |
|---------|-------|
| Base Model | Qwen2.5-0.5B-Instruct |
| Training Method | LoRA (r=16) |
| Quantization | 4-bit (inference), 16-bit (saved) |
| Context Length | 2048 tokens |
| Training Time | ~30 min on H100 |

### Output Schema

```json
{
    "title": "Article Headline",
    "date": "2024-01-15T12:00:00Z",
    "description": "Brief article summary...",
    "image_url": "https://example.com/image.jpg",
    "source_name": "Publisher Name",
    "article_url": "https://example.com/article"
}
```

---

## Cost Estimates (Modal.com)

| Operation | GPU | Time | Cost |
|-----------|-----|------|------|
| Data Generation (1000 files) | H100 | ~45 min | ~$3.00 |
| Training (3 epochs) | H100 | ~30 min | ~$2.00 |
| **Total** | | ~75 min | **~$5.00** |

---

## Version History

- **V1-V4**: T5-based (failed - outputs summaries instead of JSON)
- **V5**: Qwen2.5-0.5B with Unsloth + LoRA (current)
