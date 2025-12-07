import argparse
import re
import time
from pathlib import Path
from datetime import timedelta

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline


def clean_nepali(text: str) -> str:
    """
    Clean the translated Nepali text for pretraining:
    - Remove any English letters (A–Z, a–z)
    - Remove email addresses
    - Remove URLs
    - Remove some special symbols (#, $, &)
    - Normalize multiple spaces/newlines
    """
    # Remove Latin letters
    text = re.sub(r"[A-Za-z]", "", text)

    # Remove emails
    text = re.sub(r"\S+@\S+", "", text)

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)

    # Remove unwanted symbols
    text = re.sub(r"[#$&]", "", text)

    # Collapse multiple spaces
    text = re.sub(r"[ \t]+", " ", text)

    # Collapse multiple newlines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def stream_chunks(input_path: Path, max_chars: int = 1500):
    """
    Generator that reads a huge text file line by line and yields
    chunks of at most `max_chars` characters (approximate).
    Reduced default to 1500 to avoid max_length warnings.
    """
    buffer = []
    buffer_len = 0

    with input_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line_len = len(line)

            # If adding this line would exceed the limit, yield current buffer
            if buffer_len + line_len > max_chars and buffer:
                yield "".join(buffer).strip()
                buffer = []
                buffer_len = 0

            buffer.append(line)
            buffer_len += line_len

        # Flush any remaining text
        if buffer:
            yield "".join(buffer).strip()


def format_time(seconds: float) -> str:
    """Format seconds into a readable time string."""
    return str(timedelta(seconds=int(seconds)))


def main():
    # ============================================
    # CONFIGURE YOUR FILE PATHS HERE
    # ============================================
    INPUT_FILE = "/Volumes/research112/medicaldataset/Pubmed_Central_cleaned/text1_cleaned.txt"
    OUTPUT_FILE = "/Volumes/research112/part1nepalitranslated.txt"
    MODEL_NAME = "facebook/nllb-200-1.3B"
    MAX_CHARS = 1500  # Reduced from 2500 to avoid truncation warnings
    BATCH_SIZE = 8    # Increased from 4 for better throughput
    MAX_LENGTH = 1024 # Increased from 512 to handle longer sequences
    # ============================================
    
    parser = argparse.ArgumentParser(
        description="Translate a large English medical text file into Nepali using a Hugging Face model."
    )
    parser.add_argument(
        "input_file", 
        type=str, 
        nargs='?',
        default=INPUT_FILE,
        help=f"Path to the input English text file (default: {INPUT_FILE})"
    )
    parser.add_argument(
        "output_file", 
        type=str, 
        nargs='?',
        default=OUTPUT_FILE,
        help=f"Path to the output Nepali text file (default: {OUTPUT_FILE})"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_NAME,
        help=f"Hugging Face model name (default: {MODEL_NAME})",
    )
    parser.add_argument(
        "--max_chars",
        type=int,
        default=MAX_CHARS,
        help=f"Approximate max characters per chunk sent to the model (default: {MAX_CHARS})",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=BATCH_SIZE,
        help=f"How many chunks to translate in one batch call to the pipeline (default: {BATCH_SIZE})",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=MAX_LENGTH,
        help=f"Max length for translation model (default: {MAX_LENGTH})",
    )
    args = parser.parse_args()

    input_path = Path(args.input_file)
    output_path = Path(args.output_file)

    # Better error handling for file path
    if not input_path.exists():
        print(f"\n❌ ERROR: Input file not found!")
        print(f"Looking for: {input_path}")
        print(f"Absolute path: {input_path.absolute()}")
        
        if not input_path.parent.exists():
            print(f"\n📁 Parent directory also doesn't exist: {input_path.parent}")
            print("\nPossible issues:")
            print("1. External drive '/Volumes/research112' is not mounted")
            print("2. Path contains a typo")
            print("3. File is in a different location")
        else:
            print(f"\n📁 Parent directory exists: {input_path.parent}")
            print("Files in parent directory:")
            try:
                for item in input_path.parent.iterdir():
                    print(f"  - {item.name}")
            except Exception as e:
                print(f"  Cannot list directory: {e}")
        
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    # Check if output directory exists
    if not output_path.parent.exists():
        print(f"\n⚠️  Warning: Output directory doesn't exist: {output_path.parent}")
        print("Creating output directory...")
        output_path.parent.mkdir(parents=True, exist_ok=True)

    # Start overall timer
    script_start_time = time.time()

    print(f"\n✓ Input file found: {input_path}")
    print(f"  File size: {input_path.stat().st_size / (1024**2):.2f} MB")
    print(f"✓ Output will be saved to: {output_path}")
    print(f"\nLoading model: {args.model}")
    
    model_load_start = time.time()

    # ------------------------------
    # 1. Load tokenizer + model
    # ------------------------------
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)

    model_load_time = time.time() - model_load_start
    print(f"✓ Model loaded in {format_time(model_load_time)}")

    # Increased max_length to handle longer sequences
    translator = pipeline(
        "translation",
        model=model,
        tokenizer=tokenizer,
        src_lang="eng_Latn",
        tgt_lang="npi_Deva",
        max_length=args.max_length,
        truncation=True,
        device=0 if model.device.type == "cuda" else -1,  # Use GPU if available
    )

    print(f"\nTranslation Settings:")
    print(f"  Chunk size: {args.max_chars} chars")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Max length: {args.max_length} tokens")
    print(f"  Device: {model.device}")
    print(f"\nTranslating from: {input_path.name}")
    print(f"Writing to: {output_path.name}")
    print("-" * 60)

    # ------------------------------
    # 2. Stream + translate chunks
    # ------------------------------
    translation_start_time = time.time()
    chunk_generator = stream_chunks(input_path, max_chars=args.max_chars)

    batch = []
    total_chunks = 0
    batch_times = []
    total_chars_processed = 0

    with output_path.open("w", encoding="utf-8") as out_f:
        for chunk in chunk_generator:
            if not chunk.strip():
                continue

            batch.append(chunk)
            total_chars_processed += len(chunk)
            
            if len(batch) >= args.batch_size:
                batch_start = time.time()
                total_chunks += len(batch)
                
                translations = translator(batch)
                for t in translations:
                    nepali = t["translation_text"]
                    nepali_clean = clean_nepali(nepali)
                    out_f.write(nepali_clean + "\n\n")

                batch_time = time.time() - batch_start
                batch_times.append(batch_time)
                
                # Calculate statistics
                elapsed_time = time.time() - translation_start_time
                avg_batch_time = sum(batch_times) / len(batch_times)
                chunks_per_sec = total_chunks / elapsed_time if elapsed_time > 0 else 0
                mb_processed = total_chars_processed / (1024 * 1024)
                mb_per_sec = mb_processed / elapsed_time if elapsed_time > 0 else 0
                
                # Estimate remaining time
                input_size_mb = input_path.stat().st_size / (1024**2)
                progress_pct = (mb_processed / input_size_mb) * 100
                eta_seconds = (input_size_mb - mb_processed) / mb_per_sec if mb_per_sec > 0 else 0
                
                print(f"Chunks {total_chunks - len(batch) + 1}–{total_chunks} | "
                      f"Batch: {batch_time:.1f}s | "
                      f"Avg: {avg_batch_time:.1f}s | "
                      f"{chunks_per_sec:.2f} chunks/s | "
                      f"{progress_pct:.1f}% | "
                      f"ETA: {format_time(eta_seconds)} | "
                      f"Elapsed: {format_time(elapsed_time)}")

                batch = []

        # Translate remaining chunks
        if batch:
            batch_start = time.time()
            total_chunks += len(batch)
            
            translations = translator(batch)
            for t in translations:
                nepali = t["translation_text"]
                nepali_clean = clean_nepali(nepali)
                out_f.write(nepali_clean + "\n\n")

            batch_time = time.time() - batch_start
            batch_times.append(batch_time)
            
            elapsed_time = time.time() - translation_start_time
            print(f"Final chunks {total_chunks - len(batch) + 1}–{total_chunks} | "
                  f"Batch: {batch_time:.1f}s | "
                  f"Elapsed: {format_time(elapsed_time)}")

    # Final statistics
    total_time = time.time() - script_start_time
    translation_time = time.time() - translation_start_time
    
    print("-" * 60)
    print(f"✓ Translation complete!")
    print(f"  Total chunks: {total_chunks}")
    print(f"  Translation time: {format_time(translation_time)}")
    print(f"  Total time: {format_time(total_time)}")
    print(f"  Average speed: {total_chunks / translation_time:.2f} chunks/s")
    if batch_times:
        print(f"  Average batch time: {sum(batch_times) / len(batch_times):.2f}s")
    print(f"  Input size: {input_path.stat().st_size / (1024**2):.2f} MB")
    print(f"  Output: {output_path}")
    print(f"  Output size: {output_path.stat().st_size / (1024**2):.2f} MB")


if __name__ == "__main__":
    main()