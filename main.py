import string
import nltk
import matplotlib.pyplot as plt
from nltk.corpus import gutenberg, stopwords
from nltk.tokenize import word_tokenize
from nltk.probability import FreqDist
from nltk.stem import WordNetLemmatizer

for resource in ("gutenberg", "stopwords", "punkt", "punkt_tab", "wordnet", "omw-1.4"):
    nltk.download(resource, quiet=True)

TEXT_FILE = "shakespeare-hamlet.txt"


def plot_chart(top_words, title: str, filename: str, color: str):
    words = [item[0] for item in top_words]
    counts = [item[1] for item in top_words]

    plt.figure(figsize=(10, 5))
    bars = plt.bar(words, counts, color=color, edgecolor="black", alpha=0.85)

    for bar, count in zip(bars, counts):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(count),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.title(title)
    plt.xlabel("Words")
    plt.ylabel("Occurrences")
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)


print("=== Available Project Gutenberg texts ===")
print(gutenberg.fileids())

raw_text = gutenberg.raw(TEXT_FILE)
tokens = word_tokenize(raw_text)

total_words = len(tokens)
unique_words = len(set(tokens))
unique_words_lower = len(set(word.lower() for word in tokens))

lexical_diversity = (unique_words / total_words) * 100
avg_repeats = total_words / unique_words

print(f"\n=== Text analysis of '{TEXT_FILE}' ===")
print(f"Total number of words (tokens) in the text: {total_words}")
print(f"Number of unique words (case-sensitive): {unique_words}")
print(f"Number of unique words (case-insensitive): {unique_words_lower}")
print(f"Comparison: unique words make up {lexical_diversity:.2f}% of the total.")
print(f"On average, each unique word is repeated {avg_repeats:.2f} times in the text.")

fdist_raw = FreqDist(tokens)
top_ten_raw = fdist_raw.most_common(10)

print("\n=== Top 10 most frequent words (before cleaning) ===")
for word, count in top_ten_raw:
    print(f"  {word!r:<12} — {count}")

plot_chart(
    top_ten_raw,
    title=f"Top 10 most frequent words in '{TEXT_FILE}' (before cleaning)",
    filename="hamlet_top10_raw.png",
    color="steelblue",
)

stop_words = set(stopwords.words("english"))
punct_table = str.maketrans("", "", string.punctuation)

cleaned_words = [word.translate(punct_table).lower() for word in tokens]
cleaned_words = [
    word for word in cleaned_words
    if word.isalpha() and word not in stop_words
]

print(f"\nNumber of words after removing stop words and punctuation: {len(cleaned_words)}")
print("First 20 words after cleaning:", cleaned_words[:20])

fdist_clean = FreqDist(cleaned_words)
top_ten_clean = fdist_clean.most_common(10)

print("\n=== Top 10 most frequent words (after removing stop words and punctuation) ===")
for word, count in top_ten_clean:
    print(f"  {word:<12} — {count}")

plot_chart(
    top_ten_clean,
    title=f"Top 10 most frequent words in '{TEXT_FILE}' (after cleaning)",
    filename="hamlet_top10_clean.png",
    color="seagreen",
)

lemmatizer = WordNetLemmatizer()
lemmatized_words = [lemmatizer.lemmatize(word) for word in cleaned_words]

fdist_lemma = FreqDist(lemmatized_words)
top_ten_lemma = fdist_lemma.most_common(10)

print("\n=== Top 10 most frequent words after lemmatization (WordNetLemmatizer) ===")
for word, count in top_ten_lemma:
    print(f"  {word:<12} — {count}")

print("\nCharts saved to 'hamlet_top10_raw.png' and 'hamlet_top10_clean.png'")
plt.show()