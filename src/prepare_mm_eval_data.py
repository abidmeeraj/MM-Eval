#!/usr/bin/env python3
"""
Prepare MM-Eval Dataset for Evaluation Pipeline

This script converts the folder-based MM-Eval dataset into a unified CSV format
compatible with the existing evaluation scripts (G-Eval, OpenFactScore, 
Relevance, Diversity).

The MM-Eval dataset structure (folder-based layout):
    data/meta_eval_data/
    ├── {article_hash}_{system_name}/
    │   ├── source_doc.txt        # Original document
    │   ├── summary.txt           # Generated summary
    │   ├── source_img/           # Source images
    │   │   ├── {hash}_1.jpg
    │   │   └── ...
    │   └── summary_img/          # Selected summary images
    │       ├── {hash}_1.jpg
    │       └── ...

Output CSV columns:
    - ID: Unique identifier ({article_hash}_{system_name})
    - Article_ID: Same as ID (for compatibility)
    - article_hash: The article identifier
    - system_name: The summarization system name
    - original_text: Source document text (from source_doc.txt)
    - system_summary: Generated summary (from summary.txt)
    - generated_summary: Same as system_summary (for compatibility)
    - reference_summary: Reference summary (from _ref system for same article)
    - source_images: List of source image paths
    - selected_images: List of summary image paths
    - Human annotation columns from MM_Eval_annotations.csv (optional)

Usage:
    python src/prepare_mm_eval_data.py --output data/mm_eval_unified.csv
    python src/prepare_mm_eval_data.py --output data/mm_eval_unified.csv --limit 100
"""

import os
import sys
import json
import argparse
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm
from collections import defaultdict


# Default paths
DEFAULT_META_EVAL_PATH = "data/meta_eval_data"
DEFAULT_ANNOTATIONS_PATH = "data/MM_Eval_annotations.csv"
DEFAULT_OUTPUT_PATH = "data/mm_eval_unified.csv"


def parse_folder_name(folder_name: str) -> Tuple[str, str]:
    """
    Parse folder name to extract article_hash and system_name.
    
    Format: {article_hash}_{system_name}
    Example: 00c93d4f7e4df545b38d7c7c0e2d9aab2695bdbc_bart
    
    Returns:
        Tuple of (article_hash, system_name)
    """
    # Find the last underscore to split (system names don't contain underscores)
    parts = folder_name.rsplit('_', 1)
    if len(parts) == 2:
        return parts[0], parts[1]
    else:
        # Fallback: return full name as hash, empty system
        return folder_name, ""


def read_text_file(file_path: str) -> str:
    """Read text content from a file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read().strip()
    except Exception as e:
        print(f"Warning: Could not read {file_path}: {e}")
        return ""


def get_image_paths(folder_path: str, subfolder: str) -> List[str]:
    """
    Get list of image paths from a subfolder.
    
    Args:
        folder_path: Path to the main folder
        subfolder: Name of the image subfolder ('source_img' or 'summary_img')
        
    Returns:
        List of relative image paths
    """
    img_folder = os.path.join(folder_path, subfolder)
    if not os.path.exists(img_folder):
        return []
    
    image_paths = []
    for img_file in sorted(os.listdir(img_folder)):
        if img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp')):
            # Store full path for LMDB key
            full_path = os.path.join(img_folder, img_file)
            image_paths.append(full_path)
    
    return image_paths


def load_annotations(annotations_path: Optional[str]) -> Optional[pd.DataFrame]:
    """Load human annotations CSV if provided and present."""
    if not annotations_path:
        return None
    if not os.path.exists(annotations_path):
        print(f"Note: Annotations file not found ({annotations_path}); processing all folders.")
        return None

    df = pd.read_csv(annotations_path)
    print(f"Loaded {len(df)} annotation records")
    return df


def collect_reference_summaries(
    meta_eval_path: str,
    article_hashes: set
) -> Dict[str, str]:
    """
    Collect reference summaries from the _ref system folders.
    
    Args:
        meta_eval_path: Path to meta_eval_data folder
        article_hashes: Set of article hashes to look for
        
    Returns:
        Dictionary mapping article_hash to reference summary text
    """
    ref_summaries = {}
    
    for article_hash in tqdm(article_hashes, desc="Collecting reference summaries"):
        ref_folder = os.path.join(meta_eval_path, f"{article_hash}_ref")
        if os.path.exists(ref_folder):
            summary_file = os.path.join(ref_folder, "summary.txt")
            if os.path.exists(summary_file):
                ref_summaries[article_hash] = read_text_file(summary_file)
    
    print(f"Found {len(ref_summaries)} reference summaries")
    return ref_summaries


def process_mm_eval_data(
    meta_eval_path: str,
    annotations_path: Optional[str],
    output_path: str,
    limit: Optional[int] = None
) -> pd.DataFrame:
    """
    Process MM-Eval data and create unified CSV.
    
    Args:
        meta_eval_path: Path to meta_eval_data folder
        annotations_path: Optional path to MM_Eval_annotations.csv
        output_path: Path for output CSV
        limit: Optional limit on number of samples to process
        
    Returns:
        DataFrame with unified data
    """
    print(f"\n{'='*60}")
    print("  MM-Eval Data Preparation")
    print(f"{'='*60}")
    print(f"Meta-eval data path: {meta_eval_path}")
    print(f"Annotations path: {annotations_path or '(none)'}")
    print(f"Output path: {output_path}")

    annotations_df = load_annotations(annotations_path)
    annotation_ids = set(annotations_df['ID'].tolist()) if annotations_df is not None else None
    
    # Get all folders
    if not os.path.exists(meta_eval_path):
        print(f"Error: Meta-eval data path not found: {meta_eval_path}")
        sys.exit(1)
    
    all_folders = [f for f in os.listdir(meta_eval_path) 
                   if os.path.isdir(os.path.join(meta_eval_path, f))]
    print(f"Found {len(all_folders)} folders")
    
    if annotation_ids is not None:
        valid_folders = [f for f in all_folders if f in annotation_ids]
        print(f"Folders with annotations: {len(valid_folders)}")
    else:
        valid_folders = all_folders
        print(f"Processing all folders: {len(valid_folders)}")
    
    if limit:
        valid_folders = valid_folders[:limit]
        print(f"Limited to {limit} folders")
    
    # Collect unique article hashes for reference summaries
    article_hashes = set()
    for folder in valid_folders:
        article_hash, _ = parse_folder_name(folder)
        article_hashes.add(article_hash)
    
    # Get reference summaries
    ref_summaries = collect_reference_summaries(meta_eval_path, article_hashes)
    
    # Process each folder
    records = []
    skipped = 0
    
    for folder_name in tqdm(valid_folders, desc="Processing folders"):
        folder_path = os.path.join(meta_eval_path, folder_name)
        
        # Parse folder name
        article_hash, system_name = parse_folder_name(folder_name)
        
        # Read source document
        source_doc_path = os.path.join(folder_path, "source_doc.txt")
        source_doc = read_text_file(source_doc_path)
        
        if not source_doc:
            skipped += 1
            continue
        
        # Read generated summary
        summary_path = os.path.join(folder_path, "summary.txt")
        summary = read_text_file(summary_path)
        
        if not summary:
            skipped += 1
            continue
        
        # Get image paths
        source_images = get_image_paths(folder_path, "source_img")
        summary_images = get_image_paths(folder_path, "summary_img")
        
        # Get reference summary
        ref_summary = ref_summaries.get(article_hash, "")
        
        # Create record
        record = {
            'ID': folder_name,
            'Article_ID': folder_name,
            'article_hash': article_hash,
            'system_name': system_name,
            'original_text': source_doc,
            'system_summary': summary,
            'generated_summary': summary,  # Alias for relevance script
            'reference_summary': ref_summary,
            'source_images': json.dumps(source_images),
            'selected_images': json.dumps(summary_images),
            'num_source_images': len(source_images),
            'num_summary_images': len(summary_images),
        }
        
        records.append(record)
    
    print(f"\nProcessed {len(records)} folders, skipped {skipped}")
    
    # Create DataFrame
    df = pd.DataFrame(records)
    
    if annotations_df is not None:
        print("\nMerging with human annotations...")
        df = df.merge(annotations_df, on='ID', how='left')
    
    if annotations_df is not None:
        expected_cols = ['Relevance', 'Coherence', 'Consistency', 'Fluency',
                         'Summary_Images_Quality', 'Text_Summary_Summary_Images_Relevance',
                         'Overall_Quality']
        missing_cols = [col for col in expected_cols if col not in df.columns]
        if missing_cols:
            print(f"Warning: Missing annotation columns: {missing_cols}")
    
    # Report statistics
    print(f"\n{'='*60}")
    print("  Dataset Statistics")
    print(f"{'='*60}")
    print(f"Total samples: {len(df)}")
    print(f"Unique articles: {df['article_hash'].nunique()}")
    print(f"Systems: {df['system_name'].value_counts().to_dict()}")
    print(f"Samples with reference summary: {(df['reference_summary'] != '').sum()}")
    print(f"Samples with summary images: {(df['num_summary_images'] > 0).sum()}")
    
    # Save CSV
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nSaved unified dataset to: {output_path}")
    
    return df


def validate_output(df: pd.DataFrame):
    """Validate the output DataFrame has required columns for each script."""
    print(f"\n{'='*60}")
    print("  Validation")
    print(f"{'='*60}")
    
    # G-Eval / OpenFactScore requirements
    geval_cols = ['ID', 'original_text', 'system_summary', 'reference_summary']
    geval_missing = [c for c in geval_cols if c not in df.columns]
    if geval_missing:
        print(f"❌ G-Eval: Missing columns {geval_missing}")
    else:
        print(f"✅ G-Eval: All required columns present")
        # Check for empty values
        empty_source = (df['original_text'] == '').sum()
        empty_summary = (df['system_summary'] == '').sum()
        if empty_source > 0 or empty_summary > 0:
            print(f"   ⚠️ Warning: {empty_source} empty source docs, {empty_summary} empty summaries")
    
    # Relevance requirements
    rel_cols = ['Article_ID', 'generated_summary', 'selected_images']
    rel_missing = [c for c in rel_cols if c not in df.columns]
    if rel_missing:
        print(f"❌ Relevance: Missing columns {rel_missing}")
    else:
        print(f"✅ Relevance: All required columns present")
    
    # Diversity requirements
    div_cols = ['Article_ID', 'selected_images']
    div_missing = [c for c in div_cols if c not in df.columns]
    if div_missing:
        print(f"❌ Diversity: Missing columns {div_missing}")
    else:
        print(f"✅ Diversity: All required columns present")
    
    human_cols = ['Relevance', 'Coherence', 'Consistency', 'Fluency',
                  'Summary_Images_Quality', 'Text_Summary_Summary_Images_Relevance',
                  'Overall_Quality']
    if any(col in df.columns for col in human_cols):
        human_missing = [c for c in human_cols if c not in df.columns]
        if human_missing:
            print(f"❌ Human annotations: Missing columns {human_missing}")
        else:
            print(f"✅ Human annotations: All columns present")
            nan_counts = df[human_cols].isna().sum()
            if nan_counts.sum() > 0:
                print(f"   ⚠️ Warning: Some NaN values in human annotations")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare MM-Eval dataset for evaluation pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--meta_eval_path',
        default=DEFAULT_META_EVAL_PATH,
        help=f'Path to meta_eval_data folder (default: {DEFAULT_META_EVAL_PATH})'
    )
    parser.add_argument(
        '--annotations',
        default=None,
        help='Optional path to MM_Eval_annotations.csv (benchmark reproduction only)'
    )
    parser.add_argument(
        '--output',
        default=DEFAULT_OUTPUT_PATH,
        help=f'Output CSV path (default: {DEFAULT_OUTPUT_PATH})'
    )
    parser.add_argument(
        '--limit',
        type=int,
        default=None,
        help='Limit number of samples to process (for testing)'
    )
    
    args = parser.parse_args()
    
    # Process data
    df = process_mm_eval_data(
        meta_eval_path=args.meta_eval_path,
        annotations_path=args.annotations,
        output_path=args.output,
        limit=args.limit
    )
    
    # Validate output
    validate_output(df)
    
    print(f"\n✅ Data preparation complete!")
    print(f"   Output: {args.output}")
    print(f"   Samples: {len(df)}")


if __name__ == "__main__":
    main()

