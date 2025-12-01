"""Quick test to verify model output quality on sample files."""

import json
from pathlib import Path
from inference import HTMLExtractor, ExtractionConfig

config = ExtractionConfig(model_path='./model_output/final')
extractor = HTMLExtractor(config)

files = sorted(Path('./raw_htmls').glob('*.html'))[:10]
results = []

for f in files:
    html = f.read_text(encoding='utf-8', errors='ignore')
    result = extractor.extract(html)
    results.append({
        'file': f.name,
        **result.to_dict()
    })

with open('test_output_sample.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"✅ Tested {len(results)} files")
print(f"✅ Results saved to test_output_sample.json")

# Print summary
for r in results[:3]:  # Show first 3
    print(f"\nFile: {r['file']}")
    print(f"  Title: {r.get('title', 'N/A')[:60]}...")
    print(f"  Method: {r.get('_meta', {}).get('method', 'N/A')}")
    print(f"  Path: {r.get('_meta', {}).get('path', 'N/A')}")

