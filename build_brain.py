import os
import time
from llama_index.core import SimpleDirectoryReader
from llama_index.llms.google_genai import GoogleGenAI

from dotenv import load_dotenv
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY", "")
llm = GoogleGenAI(model="gemini-3-flash-preview")

print("Loading the massive PDF...")
# Load the 450-page PDF
documents = SimpleDirectoryReader(input_files=["test.pdf"]).load_data()

compression_instructions = """
You are a data extraction algorithm. Read the following text, completely ignore all grammar, filler words, and formatting. Extract ONLY the core entities, facts, and relationships, AND all specific numerical examples, names, and metaphors. Output strictly as a concise JSON object. No conversational text.
Text:
{text}
"""

print("Starting compression. Saving to compressed_brain.txt...")

# Open a new physical text file to save the data
with open("compressed_brain.txt", "w", encoding="utf-8") as f:
     
   for i, doc in enumerate(documents):
        print(f"Stripping grammar from page {i+1}...")
        prompt = compression_instructions.replace("{text}", doc.text)
        
        try:
            response = llm.complete(prompt)
            f.write(response.text + "\n\n")
            time.sleep(4)  # 4-second pause to prevent Google API rate-limit crashes
        except Exception as e:
            print(f"Skipped page {i+1} due to error: {e}")

print("\nCompression complete! Open 'compressed_brain.txt' in VS Code to see your data.")