# Text Splitting Strategy Comparison

## Overview
This Markdown document serves as a test file for chunk quality analysis. It includes headings, lists, and code examples.

## Why Splitting Matters
- **Context preservation** – Avoid cutting in the middle of a sentence.
- **Token efficiency** – Don't waste tokens on repeated overlaps.
- **Answer completeness** – QA systems need relevant context together.

## Example List
1. RecursiveCharacterTextSplitter: respects `\n\n`, `\n`, ` `.
2. CharacterTextSplitter: splits by fixed character length.
3. TokenTextSplitter: splits by LLM token count.

## Code Block Test
```python
def split_document(text, splitter, chunk_size, overlap):
    chunks = splitter.split_text(text)
    print(f"Total chunks: {len(chunks)}")
    for i, chunk in enumerate(chunks[:3]):
        print(f"Chunk {i+1}: {chunk[:50]}...")
    return chunks