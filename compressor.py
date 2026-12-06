import os
from llama_index.core import SimpleDirectoryReader
from llama_index.llms.google_genai import GoogleGenAI
import json

os.environ["GOOGLE_API_KEY"] = "YOUR_GOOGLE_KEY_HERE"
llm = GoogleGenAI(model="gemini-3-flash-preview")

documents = SimpleDirectoryReader(input_files=["test.pdf"]).load_data()
raw_text = documents[0].text

compression_instructions = f"""
You are a data extraction algorithm. Read the following text, completely ignore all grammar, filler words, and formatting. Extract ONLY the core entities, facts, and relationships. Output strictly as a concise JSON object. No conversational text.
Text:
{raw_text}
"""

print("Compressing text...")
response = llm.complete(compression_instructions)
compressed_text = response.text

# Calculate the exact reduction
raw_words = len(raw_text.split())
comp_words = len(compressed_text.split())
reduction_percentage = 100 - ((comp_words / raw_words) * 100)

print("\n======================================")
print("       COMPRESSION METRICS")
print("======================================")
print(f"Original Text Size : {raw_words} words")
print(f"Compressed Size    : {comp_words} words")
print(f"Total Space Saved  : {reduction_percentage:.1f}%\n")

print("======================================")
print("       RAW TEXT (Snipped)")
print("======================================")
print(raw_text[:300].strip() + "...\n")

print("======================================")
print("       EXTRACTED KNOWLEDGE GRAPH")
print("======================================")
# This forces the JSON to print vertically and cleanly
try:
    # Clean up the markdown formatting if the AI adds it
    clean_json = compressed_text.replace("```json", "").replace("```", "")
    parsed_json = json.loads(clean_json)
    print(json.dumps(parsed_json, indent=4))
except:
    print(compressed_text)