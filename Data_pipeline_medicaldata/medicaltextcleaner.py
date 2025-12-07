#!/usr/bin/env python3
"""
Medical Text Cleaner for mT5 Training
Optimized for pre-extracted PubMed abstracts and PMC full-text bodies
"""

import re
import unicodedata
from typing import List, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MedicalTextCleaner:
    """Clean extracted PubMed/PMC text for SentencePiece tokenization."""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize cleaner with configuration.
        
        Args:
            config: Dictionary with cleaning options (see default_config)
        """
        self.default_config = {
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
            'preserve_greek_letters': True,
            'preserve_math_symbols': True,
        }
        
        self.config = {**self.default_config, **(config or {})}
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Compile regex patterns for efficiency."""
        # Citations: [1], [1,2,3], [1-5], (Author et al., 2020)
        self.citation_patterns = [
            re.compile(r'\[\d+(?:[-,]\s*\d+)*\]'),  # [1], [1,2,3], [1-5]
            # Multiple citations with semicolons: (Author et al., 2020; Author2 et al., 2021)
            # Handles hyphenated names like Martinez-Gonzalez
            # Handles mixed styles: (Smith et al., 2020; Jones and Brown, 2019)
            re.compile(r'\((?:[A-Z][\w-]+(?:\s+et\s+al\.|\s+and\s+[A-Z][\w-]+),?\s+\d{4}[a-z]?)(?:\s*;\s*[A-Z][\w-]+(?:\s+et\s+al\.|\s+and\s+[A-Z][\w-]+),?\s+\d{4}[a-z]?)*\)'),
            # Single author citation: (Smith et al., 2020)
            re.compile(r'\([A-Z][\w-]+\s+et\s+al\.,?\s+\d{4}[a-z]?\)'),
            # Two author citation: (Smith and Jones, 2020)
            re.compile(r'\([A-Z][\w-]+\s+and\s+[A-Z][\w-]+,?\s+\d{4}\)'),
        ]
        
        # Author names without years (in-text citations)
        # Matches: "De Wilde et al.", "Kolaj et al.", "Wang et al."
        # Must be preceded by space or start, includes full name
        self.author_name_pattern = re.compile(r'(?:^|\s)([A-Z][\w-]+(?:\s+[A-Z][\w-]+)*\s+et\s+al\.)')
        
        # Empty or broken brackets (artifacts from removed citations)
        # Matches: [, , ], [, ], [ ], etc.
        self.empty_bracket_pattern = re.compile(r'\[\s*,?\s*(?:,\s*)*\]')
        
        # Letter-based figure/panel references
        # Matches: [A, B], [A-C], [a], etc.
        self.letter_ref_pattern = re.compile(r'\[[A-Za-z](?:\s*[,\-]\s*[A-Za-z])*\]')
        
        # Descriptive brackets (See text, etc.)
        # Matches: [See a general schematic shown], [See text], (See text), etc.
        self.descriptive_bracket_pattern = re.compile(r'[\[\(]See[^\]\)]*[\]\)]', re.IGNORECASE)
        
        # URLs
        self.url_pattern = re.compile(
            r'https?://[^\s]+|www\.[^\s]+|ftp://[^\s]+',
            re.IGNORECASE
        )
        
        # Emails
        self.email_pattern = re.compile(
            r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        )
        
        # HTML/XML tags and entities
        self.html_tag_pattern = re.compile(r'<[^>]+>')
        self.html_entity_pattern = re.compile(r'&[a-zA-Z]+;|&#\d+;')
        
        # Figure references
        self.figure_patterns = [
            re.compile(r'\(?\s*Fig(?:ure)?s?\.?\s+[S]?\d+[A-Z]?(?:[-–,]\s*[S]?\d+[A-Z]?)*\s*\)?', re.IGNORECASE),
            re.compile(r'\(?\s*see\s+Fig(?:ure)?s?\.?\s+[S]?\d+[A-Z]?\s*\)?', re.IGNORECASE),
        ]
        
        # Table references
        self.table_patterns = [
            re.compile(r'\(?\s*Tab(?:le)?s?\.?\s+[S]?\d+[A-Z]?\s*\)?', re.IGNORECASE),
            re.compile(r'\(?\s*see\s+Tab(?:le)?s?\.?\s+[S]?\d+\s*\)?', re.IGNORECASE),
        ]
        
        # Supplementary references
        self.supplementary_patterns = [
            re.compile(r'Supplementary\s+(?:Figure|Table|Material|Data|File|Information)\s+[S]?\d+', re.IGNORECASE),
            re.compile(r'Additional\s+File\s+\d+', re.IGNORECASE),
            re.compile(r'\(Supplementary[^)]*\)', re.IGNORECASE),
        ]
        
        # Abstract section labels
        self.abstract_label_pattern = re.compile(
            r'^(BACKGROUND|METHODS|RESULTS|CONCLUSIONS?|OBJECTIVE|DESIGN|SETTING|PARTICIPANTS|INTERVENTIONS|MAIN OUTCOMES?|INTERPRETATION|PURPOSE|MATERIALS AND METHODS):?\s*',
            re.MULTILINE | re.IGNORECASE
        )
        
        # Control characters
        self.control_chars_pattern = re.compile(r'[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f]')
        
        # Multiple spaces/newlines
        self.multiple_spaces = re.compile(r' {2,}')
        self.multiple_newlines = re.compile(r'\n{3,}')
    
    def remove_citations(self, text: str) -> str:
        """Remove citation references."""
        # Remove parenthetical citations with years
        for pattern in self.citation_patterns:
            text = pattern.sub('', text)
        
        # Remove author names without years (e.g., "De Wilde et al.")
        # The pattern captures the full author phrase, we replace with just the preceding space
        text = self.author_name_pattern.sub(' ', text)
        
        # Remove empty/broken brackets (artifacts from removed citations)
        text = self.empty_bracket_pattern.sub('', text)
        
        return text
    
    def remove_urls(self, text: str) -> str:
        """Remove URLs."""
        return self.url_pattern.sub('', text)
    
    def remove_emails(self, text: str) -> str:
        """Remove email addresses."""
        return self.email_pattern.sub('', text)
    
    def remove_html(self, text: str) -> str:
        """Remove HTML/XML tags and entities."""
        text = self.html_tag_pattern.sub('', text)
        text = self.html_entity_pattern.sub(' ', text)
        return text
    
    def remove_figure_refs(self, text: str) -> str:
        """Remove figure references."""
        # Remove numbered figure references
        for pattern in self.figure_patterns:
            text = pattern.sub('', text)
        
        # Remove letter-based references (e.g., [A, B], [A-C])
        text = self.letter_ref_pattern.sub('', text)
        
        # Remove descriptive brackets (e.g., [See text], [See a general schematic shown])
        text = self.descriptive_bracket_pattern.sub('', text)
        
        return text
    
    def remove_table_refs(self, text: str) -> str:
        """Remove table references."""
        for pattern in self.table_patterns:
            text = pattern.sub('', text)
        return text
    
    def remove_supplementary_refs(self, text: str) -> str:
        """Remove supplementary material references."""
        for pattern in self.supplementary_patterns:
            text = pattern.sub('', text)
        return text
    
    def remove_abstract_labels(self, text: str) -> str:
        """Remove structured abstract section labels."""
        return self.abstract_label_pattern.sub('', text)
    
    def normalize_unicode(self, text: str) -> str:
        """Normalize Unicode characters."""
        # Remove control characters
        text = self.control_chars_pattern.sub('', text)
        
        # Normalize to NFKC (compatibility composition)
        text = unicodedata.normalize('NFKC', text)
        
        # Standard replacements for common variants
        replacements = {
            '−': '-',  # Minus to hyphen
            '–': '-',  # En dash to hyphen
            '—': '-',  # Em dash to hyphen
            ''': "'",  # Smart quotes
            ''': "'",
            '"': '"',
            '"': '"',
            '…': '...',
        }
        
        for old, new in replacements.items():
            text = text.replace(old, new)
        
        return text
    
    def normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace."""
        # Replace multiple spaces with single space
        text = self.multiple_spaces.sub(' ', text)
        
        # Replace multiple newlines with double newline
        text = self.multiple_newlines.sub('\n\n', text)
        
        # Clean up spaces around newlines
        text = re.sub(r' *\n *', '\n', text)
        
        # Remove standalone numbers on their own lines (artifacts from superscripts/subscripts)
        # Examples: "15" from [15O]-water, "3" from mm³, etc.
        text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
        
        # Remove leading/trailing whitespace from lines
        lines = [line.strip() for line in text.split('\n')]
        text = '\n'.join(line for line in lines if line)
        
        return text.strip()
    
    def clean(self, text: str) -> str:
        """
        Apply all configured cleaning steps.
        
        Args:
            text: Raw text from PubMed abstract or PMC body
            
        Returns:
            Cleaned text ready for SentencePiece tokenization
        """
        if not text or not isinstance(text, str):
            return ""
        
        # Apply cleaning steps based on configuration
        if self.config['remove_html_tags']:
            text = self.remove_html(text)
        
        if self.config['remove_citations']:
            text = self.remove_citations(text)
        
        if self.config['remove_urls']:
            text = self.remove_urls(text)
        
        if self.config['remove_emails']:
            text = self.remove_emails(text)
        
        if self.config['remove_figure_refs']:
            text = self.remove_figure_refs(text)
        
        if self.config['remove_table_refs']:
            text = self.remove_table_refs(text)
        
        if self.config['remove_supplementary_refs']:
            text = self.remove_supplementary_refs(text)
        
        if self.config['remove_abstract_labels']:
            text = self.remove_abstract_labels(text)
        
        if self.config['normalize_unicode']:
            text = self.normalize_unicode(text)
        
        if self.config['normalize_whitespace']:
            text = self.normalize_whitespace(text)
        
        if self.config['lowercase']:
            text = text.lower()
        
        return text
    
    def clean_batch(self, texts: List[str], show_progress: bool = False) -> List[str]:
        """
        Clean multiple texts.
        
        Args:
            texts: List of raw texts
            show_progress: Whether to show progress bar
            
        Returns:
            List of cleaned texts
        """
        if show_progress:
            try:
                from tqdm import tqdm
                return [self.clean(text) for text in tqdm(texts, desc="Cleaning texts")]
            except ImportError:
                logger.warning("tqdm not installed, progress bar disabled")
        
        return [self.clean(text) for text in texts]
    
    def clean_file(self, input_path: str, output_path: str, 
                   encoding: str = 'utf-8') -> Dict:
        """
        Clean a text file line by line.
        
        Args:
            input_path: Path to input file
            output_path: Path to output file
            encoding: File encoding
            
        Returns:
            Statistics dictionary
        """
        total_lines = 0
        cleaned_lines = 0
        
        with open(input_path, 'r', encoding=encoding) as f_in, \
             open(output_path, 'w', encoding=encoding) as f_out:
            
            for line in f_in:
                total_lines += 1
                cleaned = self.clean(line.strip())
                
                if cleaned:
                    f_out.write(cleaned + '\n')
                    cleaned_lines += 1
        
        stats = {
            'total_lines': total_lines,
            'cleaned_lines': cleaned_lines,
            'removed_lines': total_lines - cleaned_lines,
        }
        
        logger.info(f"Processed {total_lines} lines, kept {cleaned_lines} lines")
        return stats


def main():
    """Command-line interface."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Clean PubMed/PMC extracted text for mT5 training'
    )
    parser.add_argument('input', help='Input text file (one document per line)')
    parser.add_argument('output', help='Output cleaned text file')
    parser.add_argument('--encoding', default='utf-8', help='File encoding')
    parser.add_argument('--no-citations', action='store_false', dest='remove_citations',
                       help='Keep citation references')
    parser.add_argument('--no-figures', action='store_false', dest='remove_figure_refs',
                       help='Keep figure references')
    parser.add_argument('--no-tables', action='store_false', dest='remove_table_refs',
                       help='Keep table references')
    parser.add_argument('--lowercase', action='store_true',
                       help='Convert to lowercase')
    
    args = parser.parse_args()
    
    # Build config from arguments
    config = {
        'remove_citations': args.remove_citations,
        'remove_figure_refs': args.remove_figure_refs,
        'remove_table_refs': args.remove_table_refs,
        'lowercase': args.lowercase,
    }
    
    cleaner = MedicalTextCleaner(config)
    stats = cleaner.clean_file(args.input, args.output, encoding=args.encoding)
    
    print(f"\nCleaning complete!")
    print(f"Total lines: {stats['total_lines']}")
    print(f"Cleaned lines: {stats['cleaned_lines']}")
    print(f"Removed lines: {stats['removed_lines']}")
    print(f"Output saved to: {args.output}")


if __name__ == '__main__':
    main()