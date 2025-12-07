import pandas as pd
import re
import html
import os
from tqdm import tqdm

# --- CONFIGURATION ---
INPUT_CSV = "/Volumes/research112/medicaldataset/Pubmed_Central_Cleaned/text2.csv"  # Ensure this matches your file name
OUTPUT_DIR = "/Volumes/research112/medicaldataset/cleaneddatasetpmc/text2.txt"

def clean_text_strict(text):
    if pd.isna(text) or text == "":
        return ""
    text = str(text)

    # 1. Remove citations: [1], [10-12], (Author, 2020)
    text = re.sub(r'\[\d+(?:-\d+)?\]|\([A-Za-z\s]+, \d{4}\)', '', text)
    
    # 2. Remove URLs (http/https/ftp)
    text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+|ftp://\S+', '', text)
    
    # 3. Remove Emails
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '', text)
    
    # 4. Remove HTML tags
    text = html.unescape(text)
    text = re.sub(r'<[^>]+>', '', text)

    # 5. Remove Figure/Table references (case insensitive)
    text = re.sub(r'(?:see\s+)?(?:Figure|Fig\.|Fig|Table|Tab\.|Tab)\s*\d+', '', text, flags=re.IGNORECASE)

    # 6. Remove Supplementary material references
    text = re.sub(r'(?:see\s+)?(?:Supplementary|Supp\.)\s*(?:Material|Figure|Table|Data)?', '', text, flags=re.IGNORECASE)

    # 7. Collapse multiple spaces into one
    text = re.sub(r'\s+', ' ', text).strip()

    return text

if __name__ == "__main__":
    if not os.path.exists(INPUT_CSV):
        print(f"❌ Error: File '{INPUT_CSV}' not found.")
    else:
        print(f"📂 Processing {INPUT_CSV}...")
        df = pd.read_csv(INPUT_CSV)
        
        # Clean all columns (or specify specific ones like df['clinical_notes'])
        # We convert to string to avoid errors with numbers
        for col in df.columns:
            print(f"   Cleaning column: {col}")
            df[col] = df[col].astype(str).apply(clean_text_strict)
            
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        out_path = os.path.join(OUTPUT_DIR, "cleaned_data_strict.csv")
        df.to_csv(out_path, index=False)
        print(f"✅ Done! Saved to {out_path}")