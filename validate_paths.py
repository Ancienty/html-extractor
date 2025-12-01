"""
Comprehensive validation script for HTML Extractor paths.

Tests each extraction path individually and tracks:
- Confidence levels
- Correctness (field completeness, validity)
- Time taken per article
- Success/failure rates
- Field extraction statistics
"""

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from collections import defaultdict

from inference import (
    HTMLExtractor, ExtractionConfig, ExtractionResult,
    preprocess_html, extract_from_json_ld, extract_from_meta_tags
)
from inference import QwenExtractor

# Setup logging (reduce verbosity for validation)
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# Validation results structure
@dataclass
class ArticleResult:
    """Result for a single article extraction."""
    file_name: str
    path_used: int
    extraction_method: str
    confidence: float
    time_taken_ms: float
    success: bool
    fields_extracted: Dict[str, bool]
    field_count: int
    has_title: bool
    has_date: bool
    has_description: bool
    has_image_url: bool
    has_source_name: bool
    has_article_url: bool
    title: Optional[str] = None
    error: Optional[str] = None
    skipped: bool = False
    skip_reason: Optional[str] = None

@dataclass
class PathStatistics:
    """Statistics for a specific extraction path."""
    path_number: int
    path_name: str
    total_files: int
    processed: int
    skipped: int
    successful: int
    failed: int
    success_rate: float
    avg_time_ms: float
    avg_confidence: float
    avg_fields_extracted: float
    field_extraction_rates: Dict[str, float]
    time_distribution: Dict[str, float]  # min, max, median, p95, p99

@dataclass
class ValidationReport:
    """Complete validation report."""
    test_name: str
    test_description: str
    total_files: int
    total_processed: int
    total_skipped: int
    total_successful: int
    total_failed: int
    overall_success_rate: float
    overall_avg_time_ms: float
    overall_avg_confidence: float
    path_statistics: List[PathStatistics]
    article_results: List[ArticleResult]
    timestamp: str


# =============================================================================
# PATH-SPECIFIC EXTRACTION FUNCTIONS
# =============================================================================

def extract_path_0_only(raw_html: str, config: ExtractionConfig) -> Tuple[ExtractionResult, float]:
    """Extract using only Path 0 (XML/RSS)."""
    start_time = time.time()
    
    markdown, meta_tags, json_ld = preprocess_html(
        raw_html,
        max_length=config.max_content_length
    )
    
    # Only try Path 0
    if meta_tags.get('_is_feed'):
        result = extract_from_meta_tags(meta_tags)
        if result:
            result.extraction_path = 0
            result.extraction_method = "xml_feed"
            elapsed = (time.time() - start_time) * 1000
            return result, elapsed
    
    # Path 0 not available
    elapsed = (time.time() - start_time) * 1000
    return ExtractionResult(
        extraction_method="path_0_unavailable",
        extraction_path=0,
        confidence=0.0
    ), elapsed


def extract_path_1_only(raw_html: str, config: ExtractionConfig) -> Tuple[ExtractionResult, float]:
    """Extract using only Path 1 (JSON-LD)."""
    start_time = time.time()
    
    markdown, meta_tags, json_ld = preprocess_html(
        raw_html,
        max_length=config.max_content_length
    )
    
    # Only try Path 1
    if json_ld:
        result = extract_from_json_ld(json_ld)
        if result:
            result.extraction_path = 1
            elapsed = (time.time() - start_time) * 1000
            return result, elapsed
    
    # Path 1 not available
    elapsed = (time.time() - start_time) * 1000
    return ExtractionResult(
        extraction_method="path_1_unavailable",
        extraction_path=1,
        confidence=0.0
    ), elapsed


def extract_path_2_only(raw_html: str, config: ExtractionConfig) -> Tuple[ExtractionResult, float]:
    """Extract using only Path 2 (Meta Tags)."""
    start_time = time.time()
    
    markdown, meta_tags, json_ld = preprocess_html(
        raw_html,
        max_length=config.max_content_length
    )
    
    # Only try Path 2 (skip feed detection)
    meta_tags_no_feed = {k: v for k, v in meta_tags.items() if k != '_is_feed'}
    result = extract_from_meta_tags(meta_tags_no_feed)
    
    if result and result.is_complete():
        result.extraction_path = 2
        elapsed = (time.time() - start_time) * 1000
        return result, elapsed
    
    # Path 2 failed
    elapsed = (time.time() - start_time) * 1000
    return ExtractionResult(
        extraction_method="path_2_failed",
        extraction_path=2,
        confidence=0.0
    ), elapsed


# Global model extractor for Path 3 (reuse across files)
_path_3_model_extractor = None

def extract_path_3_only(raw_html: str, config: ExtractionConfig) -> Tuple[ExtractionResult, float]:
    """Extract using only Path 3 (ML Model)."""
    global _path_3_model_extractor
    
    start_time = time.time()
    
    markdown, meta_tags, json_ld = preprocess_html(
        raw_html,
        max_length=config.max_content_length
    )
    
    # Only try Path 3 - reuse model extractor
    if _path_3_model_extractor is None:
        _path_3_model_extractor = QwenExtractor(config)
    
    result = _path_3_model_extractor.extract(markdown, meta_tags)
    
    elapsed = (time.time() - start_time) * 1000
    
    if result:
        result.extraction_path = 3
        return result, elapsed
    
    # Path 3 failed
    return ExtractionResult(
        extraction_method="path_3_failed",
        extraction_path=3,
        confidence=0.0
    ), elapsed


# Global extractor for all paths test (reuse across files)
_all_paths_extractor = None

def extract_all_paths(raw_html: str, config: ExtractionConfig) -> Tuple[ExtractionResult, float]:
    """Extract using all paths (normal waterfall)."""
    global _all_paths_extractor
    
    start_time = time.time()
    
    # Reuse extractor to avoid reloading model
    if _all_paths_extractor is None:
        _all_paths_extractor = HTMLExtractor(config)
    
    result = _all_paths_extractor.extract(raw_html)
    
    elapsed = (time.time() - start_time) * 1000
    return result, elapsed


# =============================================================================
# VALIDATION FUNCTIONS
# =============================================================================

def validate_article(
    html_file: Path,
    extract_func,
    config: ExtractionConfig
) -> ArticleResult:
    """Validate extraction for a single article."""
    try:
        html_content = html_file.read_text(encoding='utf-8', errors='ignore')
        
        if len(html_content) < 100:
            return ArticleResult(
                file_name=html_file.name,
                path_used=-1,
                extraction_method="skipped",
                confidence=0.0,
                time_taken_ms=0.0,
                success=False,
                fields_extracted={},
                field_count=0,
                has_title=False,
                has_date=False,
                has_description=False,
                has_image_url=False,
                has_source_name=False,
                has_article_url=False,
                skipped=True,
                skip_reason="File too small"
            )
        
        result, time_ms = extract_func(html_content, config)
        
        # Determine success
        success = result.is_complete() if hasattr(result, 'is_complete') else bool(result.title)
        
        # Extract fields
        fields = {
            'title': bool(result.title),
            'date': bool(result.date),
            'description': bool(result.description),
            'image_url': bool(result.image_url),
            'source_name': bool(result.source_name),
            'article_url': bool(result.article_url)
        }
        
        field_count = sum(fields.values())
        
        return ArticleResult(
            file_name=html_file.name,
            path_used=result.extraction_path,
            extraction_method=result.extraction_method,
            confidence=result.confidence,
            time_taken_ms=time_ms,
            success=success,
            fields_extracted=fields,
            field_count=field_count,
            has_title=bool(result.title),
            has_date=bool(result.date),
            has_description=bool(result.description),
            has_image_url=bool(result.image_url),
            has_source_name=bool(result.source_name),
            has_article_url=bool(result.article_url),
            title=result.title[:100] if result.title else None
        )
        
    except Exception as e:
        return ArticleResult(
            file_name=html_file.name,
            path_used=-1,
            extraction_method="error",
            confidence=0.0,
            time_taken_ms=0.0,
            success=False,
            fields_extracted={},
            field_count=0,
            has_title=False,
            has_date=False,
            has_description=False,
            has_image_url=False,
            has_source_name=False,
            has_article_url=False,
            error=str(e)
        )


def calculate_statistics(
    results: List[ArticleResult],
    path_number: int,
    path_name: str
) -> PathStatistics:
    """Calculate statistics for a path."""
    if not results:
        return PathStatistics(
            path_number=path_number,
            path_name=path_name,
            total_files=0,
            processed=0,
            skipped=0,
            successful=0,
            failed=0,
            success_rate=0.0,
            avg_time_ms=0.0,
            avg_confidence=0.0,
            avg_fields_extracted=0.0,
            field_extraction_rates={},
            time_distribution={}
        )
    
    processed = [r for r in results if not r.skipped]
    skipped = [r for r in results if r.skipped]
    successful = [r for r in processed if r.success]
    failed = [r for r in processed if not r.success]
    
    # Calculate averages
    times = [r.time_taken_ms for r in processed if r.time_taken_ms > 0]
    confidences = [r.confidence for r in processed if r.confidence > 0]
    field_counts = [r.field_count for r in processed]
    
    avg_time = sum(times) / len(times) if times else 0.0
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
    avg_fields = sum(field_counts) / len(field_counts) if field_counts else 0.0
    
    # Field extraction rates
    field_rates = {
        'title': sum(1 for r in processed if r.has_title) / len(processed) if processed else 0.0,
        'date': sum(1 for r in processed if r.has_date) / len(processed) if processed else 0.0,
        'description': sum(1 for r in processed if r.has_description) / len(processed) if processed else 0.0,
        'image_url': sum(1 for r in processed if r.has_image_url) / len(processed) if processed else 0.0,
        'source_name': sum(1 for r in processed if r.has_source_name) / len(processed) if processed else 0.0,
        'article_url': sum(1 for r in processed if r.has_article_url) / len(processed) if processed else 0.0,
    }
    
    # Time distribution
    if times:
        sorted_times = sorted(times)
        time_dist = {
            'min': min(times),
            'max': max(times),
            'median': sorted_times[len(sorted_times) // 2],
            'p95': sorted_times[int(len(sorted_times) * 0.95)] if len(sorted_times) > 1 else sorted_times[0],
            'p99': sorted_times[int(len(sorted_times) * 0.99)] if len(sorted_times) > 1 else sorted_times[-1]
        }
    else:
        time_dist = {'min': 0.0, 'max': 0.0, 'median': 0.0, 'p95': 0.0, 'p99': 0.0}
    
    return PathStatistics(
        path_number=path_number,
        path_name=path_name,
        total_files=len(results),
        processed=len(processed),
        skipped=len(skipped),
        successful=len(successful),
        failed=len(failed),
        success_rate=len(successful) / len(processed) if processed else 0.0,
        avg_time_ms=avg_time,
        avg_confidence=avg_confidence,
        avg_fields_extracted=avg_fields,
        field_extraction_rates=field_rates,
        time_distribution=time_dist
    )


def run_validation_test(
    test_name: str,
    test_description: str,
    html_files: List[Path],
    extract_func,
    config: ExtractionConfig,
    path_number: Optional[int] = None
) -> ValidationReport:
    """Run a validation test."""
    global _path_3_model_extractor, _all_paths_extractor
    
    # Reset model extractors for each test
    if path_number == 3:
        _path_3_model_extractor = None
    elif path_number is None:  # All paths test
        _all_paths_extractor = None
    
    print(f"\n{'='*60}")
    print(f"Running: {test_name}")
    print(f"{'='*60}")
    print(f"Description: {test_description}")
    print(f"Files to process: {len(html_files)}")
    print()
    
    results = []
    path_counts = defaultdict(int)
    
    for i, html_file in enumerate(html_files, 1):
        if i % 10 == 0:
            print(f"  Processing {i}/{len(html_files)}...", end='\r')
        
        result = validate_article(html_file, extract_func, config)
        results.append(result)
        
        if result.path_used >= 0:
            path_counts[result.path_used] += 1
    
    print(f"  Processed {len(html_files)} files")
    
    # Calculate overall statistics
    processed = [r for r in results if not r.skipped]
    successful = [r for r in processed if r.success]
    
    times = [r.time_taken_ms for r in processed if r.time_taken_ms > 0]
    confidences = [r.confidence for r in processed if r.confidence > 0]
    
    overall_avg_time = sum(times) / len(times) if times else 0.0
    overall_avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
    
    # Group by path for statistics
    path_stats = []
    if path_number is not None:
        # Single path test
        path_name_map = {
            0: "XML/RSS Feed",
            1: "JSON-LD",
            2: "Meta Tags",
            3: "ML Model"
        }
        path_stats.append(calculate_statistics(
            results,
            path_number,
            path_name_map.get(path_number, f"Path {path_number}")
        ))
    else:
        # All paths test - group by actual path used
        for path_num in sorted(path_counts.keys()):
            path_results = [r for r in results if r.path_used == path_num]
            path_name_map = {
                0: "XML/RSS Feed",
                1: "JSON-LD",
                2: "Meta Tags",
                3: "ML Model"
            }
            path_stats.append(calculate_statistics(
                path_results,
                path_num,
                path_name_map.get(path_num, f"Path {path_num}")
            ))
    
    report = ValidationReport(
        test_name=test_name,
        test_description=test_description,
        total_files=len(html_files),
        total_processed=len(processed),
        total_skipped=len([r for r in results if r.skipped]),
        total_successful=len(successful),
        total_failed=len(processed) - len(successful),
        overall_success_rate=len(successful) / len(processed) if processed else 0.0,
        overall_avg_time_ms=overall_avg_time,
        overall_avg_confidence=overall_avg_confidence,
        path_statistics=path_stats,
        article_results=results,
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S")
    )
    
    return report


# =============================================================================
# MAIN VALIDATION RUNNER
# =============================================================================

def main():
    """Run all validation tests."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Validate HTML Extractor paths")
    parser.add_argument("--input-dir", default="validation/raw_html_validation",
                       help="Directory containing HTML files")
    parser.add_argument("--output-dir", default="validation/json_output",
                       help="Directory for output JSON files")
    parser.add_argument("--model-path", default="./model_output/final",
                       help="Path to trained model")
    parser.add_argument("--limit", type=int, help="Limit number of files to process")
    
    args = parser.parse_args()
    
    # Setup directories
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not input_dir.exists():
        print(f"Error: Input directory not found: {input_dir}")
        return
    
    # Get HTML files
    html_files = sorted(input_dir.glob("*.html"))
    if args.limit:
        html_files = html_files[:args.limit]
    
    print(f"Found {len(html_files)} HTML files")
    
    # Create config
    config = ExtractionConfig(
        model_path=args.model_path,
        use_fast_path=True,
        use_model_fallback=True
    )
    
    # Test configurations
    tests = [
        {
            "name": "test_path_0_only",
            "description": "Test Path 0 (XML/RSS) only - skip files where path is unavailable",
            "extract_func": extract_path_0_only,
            "path_number": 0
        },
        {
            "name": "test_path_1_only",
            "description": "Test Path 1 (JSON-LD) only - skip files where path is unavailable",
            "extract_func": extract_path_1_only,
            "path_number": 1
        },
        {
            "name": "test_path_2_only",
            "description": "Test Path 2 (Meta Tags) only - skip files where path fails",
            "extract_func": extract_path_2_only,
            "path_number": 2
        },
        {
            "name": "test_path_3_only",
            "description": "Test Path 3 (ML Model) only - skip files where model fails",
            "extract_func": extract_path_3_only,
            "path_number": 3
        },
        {
            "name": "test_all_paths",
            "description": "Test all paths (waterfall) - normal operation",
            "extract_func": extract_all_paths,
            "path_number": None
        }
    ]
    
    # Run all tests
    all_reports = {}
    
    for test in tests:
        print(f"\n{'#'*60}")
        print(f"# {test['name'].upper()}")
        print(f"{'#'*60}")
        
        report = run_validation_test(
            test_name=test['name'],
            test_description=test['description'],
            html_files=html_files,
            extract_func=test['extract_func'],
            config=config,
            path_number=test['path_number']
        )
        
        all_reports[test['name']] = report
        
        # Save individual report
        output_file = output_dir / f"{test['name']}.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            # Convert dataclasses to dicts for JSON serialization
            report_dict = {
                'test_name': report.test_name,
                'test_description': report.test_description,
                'total_files': report.total_files,
                'total_processed': report.total_processed,
                'total_skipped': report.total_skipped,
                'total_successful': report.total_successful,
                'total_failed': report.total_failed,
                'overall_success_rate': report.overall_success_rate,
                'overall_avg_time_ms': report.overall_avg_time_ms,
                'overall_avg_confidence': report.overall_avg_confidence,
                'path_statistics': [asdict(ps) for ps in report.path_statistics],
                'article_results': [asdict(ar) for ar in report.article_results],
                'timestamp': report.timestamp
            }
            json.dump(report_dict, f, ensure_ascii=False, indent=2)
        
        print(f"\n✅ Saved: {output_file}")
        print(f"   Success Rate: {report.overall_success_rate*100:.1f}%")
        print(f"   Avg Time: {report.overall_avg_time_ms:.2f}ms")
        print(f"   Avg Confidence: {report.overall_avg_confidence:.2f}")
    
    # Save summary
    summary = {
        'validation_summary': {
            'total_tests': len(tests),
            'total_files': len(html_files),
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
        },
        'test_results': {
            name: {
                'success_rate': report.overall_success_rate,
                'avg_time_ms': report.overall_avg_time_ms,
                'avg_confidence': report.overall_avg_confidence,
                'total_processed': report.total_processed,
                'total_successful': report.total_successful
            }
            for name, report in all_reports.items()
        }
    }
    
    summary_file = output_dir / "validation_summary.json"
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    print(f"\n{'='*60}")
    print("VALIDATION COMPLETE")
    print(f"{'='*60}")
    print(f"✅ Summary saved: {summary_file}")
    print(f"\nAll reports saved to: {output_dir}")
    print("\nTest Results:")
    for name, report in all_reports.items():
        print(f"  {name}: {report.overall_success_rate*100:.1f}% success, "
              f"{report.overall_avg_time_ms:.2f}ms avg time")


if __name__ == "__main__":
    main()

