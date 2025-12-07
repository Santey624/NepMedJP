import argparse
import re
import time
from pathlib import Path
from datetime import timedelta
import torch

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
    """
    buffer = []
    buffer_len = 0

    with input_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line_len = len(line)
            if buffer_len + line_len > max_chars and buffer:
                yield "".join(buffer).strip()
                buffer = []
                buffer_len = 0
            buffer.append(line)
            buffer_len += line_len

        if buffer:
            yield "".join(buffer).strip()


def format_time(seconds: float) -> str:
    """Format seconds into a readable time string."""
    return str(timedelta(seconds=int(seconds)))


def main():
    # ============================================
    # CONFIGURE YOUR FILE PATHS HERE
    # ============================================
    INPUT_FILE = "/Volumes/research112/test_10kb.txt"
    OUTPUT_FILE = "/Volumes/research112/part1nepalitranslated2.txt"
    MODEL_NAME = "google/mT5-xl"
    MAX_CHARS = 900
    BATCH_SIZE = 8
    MAX_LENGTH = 1024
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
        help=f"Approximate max characters per chunk (default: {MAX_CHARS})",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=BATCH_SIZE,
        help=f"How many chunks to translate in one batch (default: {BATCH_SIZE})",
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

    if not input_path.exists():
        print(f"\n❌ ERROR: Input file not found!")
        print(f"Looking for: {input_path}")
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    if not output_path.parent.exists():
        print(f"\n⚠️  Warning: Output directory doesn't exist: {output_path.parent}")
        output_path.parent.mkdir(parents=True, exist_ok=True)

    script_start_time = time.time()

    print(f"\n✓ Input file found: {input_path}")
    print(f"  File size: {input_path.stat().st_size / (1024**2):.2f} MB")
    print(f"✓ Output will be saved to: {output_path}")
    
    # CHECK FOR MPS (Apple Silicon GPU)
    if torch.backends.mps.is_available():
        device = "mps"
        print(f"✓ MPS (Apple Silicon GPU) is available and will be used!")
    else:
        device = "cpu"
        print(f"⚠️  WARNING: MPS not available, using CPU (will be VERY slow)")
    
    print(f"\nLoading model: {args.model}")
    model_load_start = time.time()

    # Load tokenizer + model
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)
    
    # Move model to MPS device
    if device == "mps":
        model = model.to("mps")

    model_load_time = time.time() - model_load_start
    print(f"✓ Model loaded in {format_time(model_load_time)}")

    # Create translation pipeline
    translator = pipeline(
    "translation",
    model=model,
    tokenizer=tokenizer,
    src_lang="eng_Latn",
    tgt_lang="npi_Deva",
    max_length=args.max_length,
    truncation=True,
    device=device,  # ✅ Just use the device string directly
)
    print(f"\nTranslation Settings:")
    print(f"  Chunk size: {args.max_chars} chars")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Max length: {args.max_length} tokens")
    print(f"  Device: {device}")
    print(f"\nTranslating from: {input_path.name}")
    print(f"Writing to: {output_path.name}")
    print("-" * 60)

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
                
                elapsed_time = time.time() - translation_start_time
                avg_batch_time = sum(batch_times) / len(batch_times)
                chunks_per_sec = total_chunks / elapsed_time if elapsed_time > 0 else 0
                mb_processed = total_chars_processed / (1024 * 1024)
                mb_per_sec = mb_processed / elapsed_time if elapsed_time > 0 else 0
                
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
