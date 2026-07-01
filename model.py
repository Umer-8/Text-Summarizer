import re
import os
import csv
import sys
import pandas as pd
from functools import lru_cache
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS


def preprocess(text: str) -> dict:
    text = re.sub(r"\s+", " ", text).strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    lower = text.lower()
    cleaned = re.sub(r"[^a-z0-9\s]", "", lower)
    words = cleaned.split()
    words_no_stopwords = [w for w in words if w not in ENGLISH_STOP_WORDS]
    return {"sentences": sentences, "words": words_no_stopwords}


def sentences_for_length(total_sentences: int, level: str) -> int:
    level = level.lower()
    if level == "short":
        return max(1, round(total_sentences * 0.15))
    elif level == "long":
        return max(1, round(total_sentences * 0.45))
    return max(1, round(total_sentences * 0.30))


def summarize_extractive(text: str, num_sentences: int = 3) -> str:
    sentences = preprocess(text)["sentences"]
    if len(sentences) <= num_sentences:
        return " ".join(sentences)
    tfidf = TfidfVectorizer(stop_words="english")
    matrix = tfidf.fit_transform(sentences)
    scores = matrix.sum(axis=1).A1
    top_idx = sorted(scores.argsort()[::-1][:num_sentences])
    return " ".join(sentences[i] for i in top_idx)


DEFAULT_MODEL = "sshleifer/distilbart-cnn-12-6"


@lru_cache(maxsize=2)
def _load_pipeline(model_name: str = DEFAULT_MODEL):
    from transformers import pipeline
    return pipeline("summarization", model=model_name)


def length_to_token_range(level: str):
    level = level.lower()
    if level == "short":
        return (10, 40)
    elif level == "long":
        return (60, 150)
    return (30, 90)


def summarize_abstractive(text: str, length: str = "medium", model_name: str = DEFAULT_MODEL) -> str:
    text = text.strip()
    if not text:
        return ""
    min_len, max_len = length_to_token_range(length)
    try:
        summarizer = _load_pipeline(model_name)
    except Exception as e:
        return f"[Abstractive summarization unavailable: {e}]"
    try:
        result = summarizer(text[:4000], min_length=min_len, max_length=max_len, do_sample=False)
        return result[0]["summary_text"].strip()
    except Exception as e:
        return f"[Abstractive summarization failed: {e}]"


def try_rouge(reference: str, candidate: str):
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        return None
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    return scorer.score(reference, candidate)


def compare_summaries(original: str, extractive_summary: str, abstractive_summary: str) -> dict:
    orig_words = len(original.split())
    ext_words = len(extractive_summary.split())
    abs_words = len(abstractive_summary.split())
    rouge = try_rouge(extractive_summary, abstractive_summary)
    return {
        "original_words": orig_words,
        "extractive_words": ext_words,
        "abstractive_words": abs_words,
        "extractive_ratio": ext_words / max(orig_words, 1),
        "abstractive_ratio": abs_words / max(orig_words, 1),
        "rouge": rouge,
    }


def save_results(original, extractive_summary, abstractive_summary, fmt="txt", filename="summary_output"):
    os.makedirs("outputs", exist_ok=True)
    if fmt == "csv":
        path = f"outputs/{filename}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["type", "text"])
            writer.writerow(["original", original])
            writer.writerow(["extractive", extractive_summary])
            writer.writerow(["abstractive", abstractive_summary])
    else:
        path = f"outputs/{filename}.txt"
        with open(path, "w", encoding="utf-8") as f:
            f.write("ORIGINAL TEXT\n" + "=" * 40 + "\n" + original + "\n\n")
            f.write("EXTRACTIVE SUMMARY\n" + "=" * 40 + "\n" + extractive_summary + "\n\n")
            f.write("ABSTRACTIVE SUMMARY\n" + "=" * 40 + "\n" + abstractive_summary + "\n")
    return path


def load_dataset(path: str = "sample_texts_with_summaries.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def choose_length() -> str:
    print("\nSummary length: [1] Short  [2] Medium  [3] Long")
    choice = input("Choose (default 2): ").strip()
    return {"1": "short", "2": "medium", "3": "long"}.get(choice, "medium")


def run_pipeline(text: str, length: str = "medium") -> dict:
    total_sentences = len(preprocess(text)["sentences"])
    n_sentences = sentences_for_length(total_sentences, length)
    extractive_summary = summarize_extractive(text, num_sentences=n_sentences)
    abstractive_summary = summarize_abstractive(text, length=length)
    comparison = compare_summaries(text, extractive_summary, abstractive_summary)
    return {
        "original": text,
        "extractive_summary": extractive_summary,
        "abstractive_summary": abstractive_summary,
        "comparison": comparison,
    }


def print_result(result: dict):
    print("\n" + "=" * 70)
    print("ORIGINAL TEXT")
    print("=" * 70)
    print(result["original"])
    print("\n" + "-" * 70)
    print("EXTRACTIVE SUMMARY")
    print("-" * 70)
    print(result["extractive_summary"])
    print("\n" + "-" * 70)
    print("ABSTRACTIVE SUMMARY")
    print("-" * 70)
    print(result["abstractive_summary"])
    c = result["comparison"]
    print("\n" + "=" * 70)
    print("COMPARISON")
    print("=" * 70)
    print(f"Original words: {c['original_words']}")
    print(f"Extractive words: {c['extractive_words']} ({c['extractive_ratio']*100:.1f}%)")
    print(f"Abstractive words: {c['abstractive_words']} ({c['abstractive_ratio']*100:.1f}%)")
    if c["rouge"]:
        for k, v in c["rouge"].items():
            print(f"{k}: precision={v.precision:.3f} recall={v.recall:.3f} f1={v.fmeasure:.3f}")


def main():
    df = load_dataset()
    while True:
        print("\n[1] Use a sample text  [2] Paste my own text  [3] Exit")
        choice = input("Choose an option: ").strip()
        if choice == "3":
            sys.exit(0)
        elif choice == "1":
            for i, row in df.iterrows():
                print(f"  {i+1}. {row['title']}")
            idx = input(f"Pick a sample (1-{len(df)}): ").strip()
            try:
                text = df.loc[int(idx) - 1, "text"]
            except (ValueError, IndexError, KeyError):
                print("Invalid choice.")
                continue
        elif choice == "2":
            print("Paste your text, then press Enter twice to finish:")
            lines = []
            while True:
                line = input()
                if line == "":
                    break
                lines.append(line)
            text = " ".join(lines).strip()
            if not text:
                continue
        else:
            continue

        length = choose_length()
        result = run_pipeline(text, length=length)
        print_result(result)

        save = input("\nSave results? [1] .txt  [2] .csv  [Enter to skip]: ").strip()
        if save == "1":
            path = save_results(result["original"], result["extractive_summary"], result["abstractive_summary"], fmt="txt")
            print(f"Saved to {path}")
        elif save == "2":
            path = save_results(result["original"], result["extractive_summary"], result["abstractive_summary"], fmt="csv")
            print(f"Saved to {path}")


if __name__ == "__main__":
    main()
