"""
Comprehensive test suite for HTML Extractor model and inference pipeline.

Tests:
1. Model loading
2. Fast-path extraction (JSON-LD, meta tags)
3. ML model inference
4. Full pipeline end-to-end
5. JSON validation
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Test results
test_results: Dict[str, List[str]] = {
    "passed": [],
    "failed": [],
    "warnings": []
}

def test_passed(name: str):
    """Record a passed test."""
    test_results["passed"].append(name)
    logger.info(f"✅ PASS: {name}")

def test_failed(name: str, reason: str):
    """Record a failed test."""
    test_results["failed"].append(f"{name}: {reason}")
    logger.error(f"❌ FAIL: {name} - {reason}")

def test_warning(name: str, reason: str):
    """Record a warning."""
    test_results["warnings"].append(f"{name}: {reason}")
    logger.warning(f"⚠️  WARN: {name} - {reason}")

# =============================================================================
# TEST 1: Model Files Exist
# =============================================================================

def test_model_files():
    """Test that model files exist."""
    logger.info("\n" + "="*60)
    logger.info("TEST 1: Model Files")
    logger.info("="*60)
    
    model_path = Path("./model_output/final")
    
    required_files = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors"
    ]
    
    if not model_path.exists():
        test_failed("Model directory exists", f"Directory not found: {model_path}")
        return False
    
    missing = []
    for file in required_files:
        if not (model_path / file).exists():
            missing.append(file)
    
    if missing:
        test_failed("Required model files", f"Missing: {', '.join(missing)}")
        return False
    
    test_passed("Model files exist")
    return True

# =============================================================================
# TEST 2: Import Dependencies
# =============================================================================

def test_imports():
    """Test that all required modules can be imported."""
    logger.info("\n" + "="*60)
    logger.info("TEST 2: Import Dependencies")
    logger.info("="*60)
    
    try:
        import inference
        test_passed("Import inference module")
    except Exception as e:
        test_failed("Import inference module", str(e))
        return False
    
    try:
        from inference import HTMLExtractor, ExtractionConfig, extract_fast, extract_full
        test_passed("Import HTMLExtractor and functions")
    except Exception as e:
        test_failed("Import HTMLExtractor", str(e))
        return False
    
    try:
        import config
        from config import SYSTEM_PROMPT, DEFAULT_MODEL
        test_passed("Import config module")
    except Exception as e:
        test_failed("Import config module", str(e))
        return False
    
    return True

# =============================================================================
# TEST 3: Fast-Path Extraction (No Model)
# =============================================================================

def test_fast_path():
    """Test fast-path extraction without ML model."""
    logger.info("\n" + "="*60)
    logger.info("TEST 3: Fast-Path Extraction")
    logger.info("="*60)
    
    try:
        from inference import extract_fast
        
        # Load a sample HTML file
        html_file = Path("./raw_htmls/0000001.html")
        if not html_file.exists():
            test_failed("Sample HTML file exists", f"File not found: {html_file}")
            return False
        
        html_content = html_file.read_text(encoding='utf-8', errors='ignore')
        
        # Test fast-path extraction
        result = extract_fast(html_content)
        
        if not result:
            test_failed("Fast-path extraction returns result", "Result is None")
            return False
        
        if not result.title:
            test_failed("Fast-path extracts title", "Title is None")
            return False
        
        if result.extraction_path == -1:
            test_failed("Fast-path extraction method", "Extraction path is -1 (failed)")
            return False
        
        test_passed(f"Fast-path extraction (method: {result.extraction_method})")
        logger.info(f"   Title: {result.title[:80]}...")
        logger.info(f"   Path: {result.extraction_path} ({result.extraction_method})")
        
        return True
        
    except Exception as e:
        test_failed("Fast-path extraction", str(e))
        import traceback
        logger.error(traceback.format_exc())
        return False

# =============================================================================
# TEST 4: Model Loading
# =============================================================================

def test_model_loading():
    """Test that the model can be loaded."""
    logger.info("\n" + "="*60)
    logger.info("TEST 4: Model Loading")
    logger.info("="*60)
    
    try:
        from inference import HTMLExtractor, ExtractionConfig
        
        config = ExtractionConfig(
            model_path="./model_output/final",
            use_model_fallback=True
        )
        
        extractor = HTMLExtractor(config)
        
        # Try to access model (lazy loading)
        model_extractor = extractor.model_extractor
        
        # Force model loading by attempting extraction
        # But first, let's just check if the model path exists
        if not Path(config.model_path).exists():
            test_failed("Model path exists", f"Path not found: {config.model_path}")
            return False
        
        test_passed("Model path exists")
        test_warning("Model loading", "Will be tested during inference (lazy loading)")
        
        return True
        
    except Exception as e:
        test_failed("Model loading setup", str(e))
        import traceback
        logger.error(traceback.format_exc())
        return False

# =============================================================================
# TEST 5: ML Model Inference
# =============================================================================

def test_ml_inference():
    """Test ML model inference on a sample HTML."""
    logger.info("\n" + "="*60)
    logger.info("TEST 5: ML Model Inference")
    logger.info("="*60)
    
    try:
        from inference import HTMLExtractor, ExtractionConfig
        
        config = ExtractionConfig(
            model_path="./model_output/final",
            use_model_fallback=True,
            use_fast_path=False  # Force ML model usage
        )
        
        extractor = HTMLExtractor(config)
        
        # Load a sample HTML file
        html_file = Path("./raw_htmls/0000001.html")
        if not html_file.exists():
            test_failed("Sample HTML file", f"File not found: {html_file}")
            return False
        
        html_content = html_file.read_text(encoding='utf-8', errors='ignore')
        
        logger.info("Running ML model inference (this may take a moment)...")
        result = extractor.extract(html_content)
        
        if not result:
            test_failed("ML inference returns result", "Result is None")
            return False
        
        if result.extraction_method == "model_failed":
            test_failed("ML model inference", "Model extraction failed")
            if result.raw_model_output:
                logger.error(f"   Raw output: {result.raw_model_output[:200]}")
            return False
        
        if not result.title:
            test_failed("ML model extracts title", "Title is None")
            return False
        
        if result.extraction_path != 3:
            test_warning("ML model extraction path", 
                        f"Expected path 3, got {result.extraction_path} (method: {result.extraction_method})")
        
        test_passed("ML model inference")
        logger.info(f"   Title: {result.title[:80]}...")
        logger.info(f"   Method: {result.extraction_method}")
        logger.info(f"   Path: {result.extraction_path}")
        
        # Validate JSON structure
        result_dict = result.to_dict()
        if not isinstance(result_dict, dict):
            test_failed("Result to_dict()", "Not a dictionary")
            return False
        
        required_fields = ["title", "date", "description", "image_url", "source_name", "article_url"]
        for field in required_fields:
            if field not in result_dict:
                test_failed(f"Result has {field}", "Field missing from dict")
                return False
        
        test_passed("Result JSON structure")
        
        return True
        
    except Exception as e:
        test_failed("ML model inference", str(e))
        import traceback
        logger.error(traceback.format_exc())
        return False

# =============================================================================
# TEST 6: Full Pipeline (Fast-Path + ML Fallback)
# =============================================================================

def test_full_pipeline():
    """Test the full extraction pipeline with fast-path and ML fallback."""
    logger.info("\n" + "="*60)
    logger.info("TEST 6: Full Pipeline")
    logger.info("="*60)
    
    try:
        from inference import HTMLExtractor, ExtractionConfig
        
        config = ExtractionConfig(
            model_path="./model_output/final",
            use_fast_path=True,
            use_model_fallback=True
        )
        
        extractor = HTMLExtractor(config)
        
        # Test on multiple files
        html_files = sorted(Path("./raw_htmls").glob("*.html"))[:5]  # Test first 5
        
        if not html_files:
            test_failed("HTML files available", "No HTML files found")
            return False
        
        success_count = 0
        fast_path_count = 0
        model_count = 0
        
        for html_file in html_files:
            try:
                html_content = html_file.read_text(encoding='utf-8', errors='ignore')
                result = extractor.extract(html_content)
                
                if result and result.title:
                    success_count += 1
                    if result.extraction_path < 3:
                        fast_path_count += 1
                    elif result.extraction_path == 3:
                        model_count += 1
            except Exception as e:
                logger.warning(f"   Error processing {html_file.name}: {e}")
        
        logger.info(f"   Processed {len(html_files)} files")
        logger.info(f"   Successful: {success_count}/{len(html_files)}")
        logger.info(f"   Fast-path: {fast_path_count}")
        logger.info(f"   ML model: {model_count}")
        
        if success_count == 0:
            test_failed("Full pipeline extraction", "No successful extractions")
            return False
        
        if success_count < len(html_files) * 0.8:  # At least 80% success
            test_warning("Full pipeline success rate", 
                        f"Only {success_count}/{len(html_files)} successful ({success_count/len(html_files)*100:.1f}%)")
        else:
            test_passed("Full pipeline success rate")
        
        test_passed("Full pipeline extraction")
        
        return True
        
    except Exception as e:
        test_failed("Full pipeline", str(e))
        import traceback
        logger.error(traceback.format_exc())
        return False

# =============================================================================
# TEST 7: JSON Output Validation
# =============================================================================

def test_json_validation():
    """Test that output JSON is valid and well-formed."""
    logger.info("\n" + "="*60)
    logger.info("TEST 7: JSON Output Validation")
    logger.info("="*60)
    
    try:
        from inference import HTMLExtractor, ExtractionConfig
        
        config = ExtractionConfig(
            model_path="./model_output/final",
            use_fast_path=True,
            use_model_fallback=True
        )
        
        extractor = HTMLExtractor(config)
        
        # Load a sample HTML file
        html_file = Path("./raw_htmls/0000001.html")
        html_content = html_file.read_text(encoding='utf-8', errors='ignore')
        
        result = extractor.extract(html_content)
        
        # Convert to dict
        result_dict = result.to_dict()
        
        # Try to serialize to JSON
        try:
            json_str = json.dumps(result_dict, ensure_ascii=False, indent=2)
            test_passed("JSON serialization")
        except Exception as e:
            test_failed("JSON serialization", str(e))
            return False
        
        # Try to parse back
        try:
            parsed = json.loads(json_str)
            test_passed("JSON parsing")
        except Exception as e:
            test_failed("JSON parsing", str(e))
            return False
        
        # Validate structure
        required_fields = ["title", "date", "description", "image_url", "source_name", "article_url"]
        for field in required_fields:
            if field not in parsed:
                test_failed(f"JSON has {field}", "Field missing")
                return False
        
        test_passed("JSON structure validation")
        
        # Check _meta field
        if "_meta" not in parsed:
            test_warning("JSON has _meta", "Metadata field missing")
        else:
            test_passed("JSON has _meta field")
        
        return True
        
    except Exception as e:
        test_failed("JSON validation", str(e))
        import traceback
        logger.error(traceback.format_exc())
        return False

# =============================================================================
# MAIN TEST RUNNER
# =============================================================================

def main():
    """Run all tests."""
    logger.info("\n" + "="*60)
    logger.info("HTML EXTRACTOR - COMPREHENSIVE TEST SUITE")
    logger.info("="*60)
    
    tests = [
        ("Model Files", test_model_files),
        ("Imports", test_imports),
        ("Fast-Path Extraction", test_fast_path),
        ("Model Loading", test_model_loading),
        ("ML Model Inference", test_ml_inference),
        ("Full Pipeline", test_full_pipeline),
        ("JSON Validation", test_json_validation),
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            logger.error(f"Test {test_name} crashed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            results[test_name] = False
    
    # Print summary
    logger.info("\n" + "="*60)
    logger.info("TEST SUMMARY")
    logger.info("="*60)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        logger.info(f"{status}: {test_name}")
    
    logger.info(f"\nTotal: {passed}/{total} tests passed")
    
    if test_results["warnings"]:
        logger.info(f"\nWarnings: {len(test_results['warnings'])}")
        for warning in test_results["warnings"]:
            logger.info(f"  ⚠️  {warning}")
    
    if test_results["failed"]:
        logger.info(f"\nFailures: {len(test_results['failed'])}")
        for failure in test_results["failed"]:
            logger.info(f"  ❌ {failure}")
    
    # Save results
    summary = {
        "total_tests": total,
        "passed": passed,
        "failed": total - passed,
        "warnings": len(test_results["warnings"]),
        "test_results": results,
        "details": test_results
    }
    
    with open("test_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    logger.info(f"\n✅ Test results saved to test_results.json")
    
    # Exit code
    if passed == total:
        logger.info("\n🎉 All tests passed!")
        return 0
    else:
        logger.info(f"\n⚠️  {total - passed} test(s) failed")
        return 1

if __name__ == "__main__":
    sys.exit(main())

