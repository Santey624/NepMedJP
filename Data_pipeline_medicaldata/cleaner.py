import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

# 1. SETUP MODEL (Fixed for DeepSeek V3.2)
MODEL_ID = "deepseek-ai/DeepSeek-V3.2-Exp"  # Use the 'Exp' version if standard V3.2 fails

print(f"🚀 Loading {MODEL_ID}...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, 
        trust_remote_code=True, 
        torch_dtype=torch.bfloat16, # V3 models prefer bfloat16
        device_map="auto"
    )
except KeyError as e:
    print("\n❌ CRITICAL ERROR: Your 'transformers' library is too old.")
    print("Please run: pip install --upgrade transformers\n")
    raise e

def clean_with_llm(text):
    if pd.isna(text) or text == "": 
        return ""
    
    # Strict prompt to minimize hallucinations
    prompt = f"""
    You are a text cleaning tool.
    Rule 1: Remove URLs, HTML tags, and citations like [1].
    Rule 2: DO NOT change, rephrase, or fix any other words.
    Rule 3: Return ONLY the cleaned text.
    
    Input: {text}
    Output:"""
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    # Generate with strict settings
    outputs = model.generate(
        **inputs, 
        max_new_tokens=len(text) + 50, # Limit output length to prevent rambling
        temperature=0.1,               # Minimal creativity
        do_sample=False                # Deterministic
    )
    
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract only the output part (remove the prompt)
    cleaned_text = result.replace(prompt, "").strip()
    return cleaned_text

# 2. RUN PROCESSING
df = pd.read_csv("/Volumes/research112/medicaldataset/Pubmed_Central_Cleaned/text2.csv")
tqdm.pandas()
df['cleaned_text'] = df['raw_text'].progress_apply(clean_with_llm)
df.to_csv("cleaned_data_llm.csv", index=False)