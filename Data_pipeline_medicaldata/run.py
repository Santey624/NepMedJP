#!/usr/bin/env python3
"""
Quick Start: Clean Medical Text from CSV Files
Process PubMed abstracts or PMC body text stored in CSV format
"""

import csv
import argparse
from pathlib import Path
from typing import Optional
from tqdm import tqdm
from medicaltextcleaner import MedicalTextCleaner


def clean_csv_to_text(
    input_csv: str,
    output_txt: str,
    text_column: str = 'text',
    separator: str = ',',
    encoding: str = 'utf-8',
    skip_header: bool = True,
    show_progress: bool = True
):
    """
    Load CSV file, clean medical text, and save to text file.
    
    Args:
        input_csv: Path to input CSV file
        output_txt: Path to output text file
        text_column: Name of column containing text (default: 'text')
        separator: CSV separator (default: ',')
        encoding: File encoding (default: 'utf-8')
        skip_header: Whether CSV has header row (default: True)
        show_progress: Show progress bar (default: True)
    """
    
    print(f"Loading CSV file: {input_csv}")
    
    # Initialize cleaner with optimal settings for mT5
    cleaner = MedicalTextCleaner({
        'remove_citations': True,
        'remove_urls': True,
        'remove_emails': True,
        'remove_html_tags': True,
        'remove_figure_refs': True,
        'remove_table_refs': True,
        'remove_supplementary_refs': True,
        'remove_abstract_labels': True,
        'normalize_whitespace': True,
        'normalize_unicode': True,
        'lowercase': False,
    })
    
    # Step 1: Load input CSV file
    texts = []
    text_col_idx = None
    
    with open(input_csv, 'r', encoding=encoding, newline='') as csvfile:
        reader = csv.reader(csvfile, delimiter=separator)
        
        # Handle header row
        if skip_header:
            header = next(reader)
            try:
                text_col_idx = header.index(text_column)
                print(f"Found text column '{text_column}' at index {text_col_idx}")
            except ValueError:
                print(f"Warning: Column '{text_column}' not found in header: {header}")
                print(f"Using first column instead")
                text_col_idx = 0
        else:
            text_col_idx = 0
        
        # Read all texts
        for row in reader:
            if len(row) > text_col_idx:
                texts.append(row[text_col_idx])
    
    total_texts = len(texts)
    print(f"Loaded {total_texts} texts from CSV")
    
    # Step 2: Apply MedicalTextCleaner
    print("Cleaning texts...")
    cleaned_texts = []
    
    iterator = tqdm(texts, desc="Cleaning") if show_progress else texts
    
    for text in iterator:
        cleaned = cleaner.clean(text)
        if cleaned:  # Only keep non-empty cleaned texts
            cleaned_texts.append(cleaned)
    
    print(f"Cleaned {len(cleaned_texts)} texts (removed {total_texts - len(cleaned_texts)} empty)")
    
    # Step 3: Save to output text file
    print(f"Saving to: {output_txt}")
    
    with open(output_txt, 'w', encoding=encoding) as f:
        for cleaned_text in cleaned_texts:
            f.write(cleaned_text + '\n')
    
    print(f"✓ Done! Saved {len(cleaned_texts)} cleaned texts to {output_txt}")
    
    # Print statistics
    print("\n" + "="*60)
    print("Statistics:")
    print(f"  Input texts:    {total_texts:,}")
    print(f"  Output texts:   {len(cleaned_texts):,}")
    print(f"  Removed empty:  {total_texts - len(cleaned_texts):,}")
    print("="*60)


def main():
    """Command-line interface for quick start."""
    
    # Default file paths - CHANGE THESE TO YOUR PATHS
    DEFAULT_INPUT = '/Volumes/research112/medicaldataset/Pubmed_Central_Cleaned/text2.csv'
    DEFAULT_OUTPUT = '/Volumes/research112/medicaldataset/cleaneddatasetpmc/text2_cleaned.txt'
    DEFAULT_COLUMN = 'body'
    
    parser = argparse.ArgumentParser(
        description='Quick Start: Clean medical text from CSV to TXT',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use default paths (set in script)
  python quick_start.py
  
  # Specify custom paths
  python quick_start.py input.csv output.txt
  
  # Specify text column name
  python quick_start.py input.csv output.txt --column abstract
  
  # Tab-separated file
  python quick_start.py input.tsv output.txt --separator tab
  
  # No header row in CSV
  python quick_start.py input.csv output.txt --no-header
        """
    )
    
    parser.add_argument('input_csv', nargs='?', default=DEFAULT_INPUT,
                       help=f'Input CSV file with medical texts (default: {DEFAULT_INPUT})')
    parser.add_argument('output_txt', nargs='?', default=DEFAULT_OUTPUT,
                       help=f'Output text file (default: {DEFAULT_OUTPUT})')
    parser.add_argument('--column', default=DEFAULT_COLUMN,
                       help=f'Name of column containing text (default: {DEFAULT_COLUMN})')
    parser.add_argument('--separator', default=',',
                       help='CSV separator: comma, tab, or custom char (default: comma)')
    parser.add_argument('--encoding', default='utf-8',
                       help='File encoding (default: utf-8)')
    parser.add_argument('--no-header', action='store_true',
                       help='CSV has no header row (uses first column)')
    parser.add_argument('--no-progress', action='store_true',
                       help='Disable progress bar')
    
    args = parser.parse_args()
    
    # Handle separator shortcuts
    separator_map = {
        'comma': ',',
        'tab': '\t',
        'pipe': '|',
        'semicolon': ';',
    }
    separator = separator_map.get(args.separator.lower(), args.separator)
    
    # Run cleaning
    clean_csv_to_text(
        input_csv=args.input_csv,
        output_txt=args.output_txt,
        text_column=args.column,
        separator=separator,
        encoding=args.encoding,
        skip_header=not args.no_header,
        show_progress=not args.no_progress
    )


if __name__ == '__main__':
    main()