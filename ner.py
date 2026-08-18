#!/usr/bin/env python3
"""XLM-RoBERTa Named Entity Recognition"""
from transformers import pipeline

def predict_entities(text: str, model_name: str = "xlm-roberta-large-finetuned-conll03-english"):
    ner = pipeline("ner", model=model_name, aggregation_strategy="simple")
    entities = ner(text)
    return [{"entity": e["entity_group"], "word": e["word"], "score": round(e["score"], 4)} for e in entities]

def main():
    import sys
    text = sys.argv[1] if len(sys.argv) > 1 else "Apple Inc. was founded by Steve Jobs in Cupertino, California."
    entities = predict_entities(text)
    for e in entities:
        print(f"  {e['entity']:10s} {e['word']:20s} {e['score']:.4f}")

if __name__ == "__main__":
    main()
