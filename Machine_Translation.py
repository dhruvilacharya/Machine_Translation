import warnings
warnings.filterwarnings('ignore')

from transformers import MarianMTModel, MarianTokenizer
import pandas as pd
from nltk.translate.bleu_score import sentence_bleu, corpus_bleu
from nltk.translate.bleu_score import SmoothingFunction
import nltk

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
except:
    pass

print("=" * 80)
print("MACHINE TRANSLATION")
print("=" * 80)

print("\n" + "=" * 80)
print("PART A: SETTING UP MACHINE TRANSLATION MODEL")
print("=" * 80)

class TranslationModel:
    """
    A class to handle translation using Hugging Face pre-trained models
    """

    def __init__(self, model_name="Helsinki-NLP/opus-mt-en-fr"):
        """
        Initialize the translation model

        Args:
            model_name: Name of the pre-trained model from Hugging Face
                       Default: English to French translation model
        """
        print(f"\nLoading model: {model_name}")
        print("This may take a moment on first run...")

        try:
            self.tokenizer = MarianTokenizer.from_pretrained(model_name)
            self.model = MarianMTModel.from_pretrained(model_name)
            self.model_name = model_name

            # Extract language pair from model name
            if "en-fr" in model_name:
                self.source_lang = "English"
                self.target_lang = "French"
            elif "en-de" in model_name:
                self.source_lang = "English"
                self.target_lang = "German"
            elif "en-es" in model_name:
                self.source_lang = "English"
                self.target_lang = "Spanish"
            else:
                self.source_lang = "Source"
                self.target_lang = "Target"

            print(f"✓ Model loaded successfully!")
            print(f"  Translation direction: {self.source_lang} → {self.target_lang}")

        except Exception as e:
            print(f"Error loading model: {e}")
            print("Please ensure you have an internet connection and transformers is installed")
            raise

    def translate_sentence(self, sentence):
        """
        Translate a single sentence from source to target language

        Args:
            sentence: Input sentence in source language

        Returns:
            Translated sentence in target language
        """
        # Tokenize the input
        inputs = self.tokenizer(sentence, return_tensors="pt", padding=True, truncation=True, max_length=512)

        # Generate translation
        translated = self.model.generate(**inputs, max_length=512, num_beams=4, early_stopping=True)

        # Decode the output
        translation = self.tokenizer.decode(translated[0], skip_special_tokens=True)

        return translation

    def translate_and_display(self, sentence):
        """
        Translate a sentence and display both source and translation

        Args:
            sentence: Input sentence in source language

        Returns:
            Translated sentence
        """
        translation = self.translate_sentence(sentence)
        print(f"\n{self.source_lang}: {sentence}")
        print(f"{self.target_lang}: {translation}")
        return translation


# Initialize the translation model (English to French)
print("\n1. Initializing Translation Model")
print("-" * 40)
translator = TranslationModel("Helsinki-NLP/opus-mt-en-fr")

# Test sentences for Part A
print("\n2. Testing Translation Function")
print("-" * 40)

test_sentences = [
    "Hello, how are you today?",
    "Machine translation is a fascinating field of artificial intelligence.",
    "The weather is beautiful this morning.",
    "I love learning new languages and cultures.",
    "Technology makes the world more connected than ever before."
]

print(f"\nTranslating {len(test_sentences)} test sentences:")
translations_test = []

for i, sentence in enumerate(test_sentences, 1):
    print(f"\nTest {i}:")
    translation = translator.translate_and_display(sentence)
    translations_test.append(translation)

print("\n" + "=" * 80)
print("PART B: CUSTOM DATASET TRANSLATION")
print("=" * 80)

# Create a custom dataset of sentences
custom_dataset = [
    "The sun rises in the east every morning.",
    "Books are windows to different worlds and perspectives.",
    "Coffee is one of the most popular beverages worldwide.",
    "Learning programming opens many career opportunities.",
    "Music has the power to evoke strong emotions.",
    "Regular exercise is essential for good health.",
    "The internet has revolutionized how we communicate.",
    "Cooking at home can be both fun and economical.",
    "Travel broadens the mind and enriches the soul.",
    "Education is the key to personal and societal progress.",
    "Art allows us to express what words cannot.",
    "Nature provides endless inspiration for creativity."
]

print(f"\n1. Translating custom dataset of {len(custom_dataset)} sentences")
print("-" * 40)

# Translate all sentences
translated_dataset = []
for i, sentence in enumerate(custom_dataset, 1):
    print(f"\nTranslating sentence {i}/{len(custom_dataset)}...")
    translation = translator.translate_sentence(sentence)
    translated_dataset.append(translation)
    print(f"  ✓ {sentence[:50]}...")

# Create DataFrame and save to CSV
print("\n2. Saving translations to CSV file")
print("-" * 40)

df = pd.DataFrame({
    'Source Sentence': custom_dataset,
    'Translated Sentence': translated_dataset
})

# Save to CSV
csv_filename = 'translation_results.csv'
df.to_csv(csv_filename, index=False, encoding='utf-8')
print(f"✓ Results saved to '{csv_filename}'")

# Display the DataFrame
print("\n3. Translation Results Preview:")
print("-" * 40)
print(df.to_string(index=False, max_colwidth=50))

print("\n" + "=" * 80)
print("PART C: MODEL PERFORMANCE EVALUATION")
print("=" * 80)

# For evaluation, we'll use a subset with reference translations
# These are manually created reference translations for comparison

evaluation_sentences = [
    "Hello, how are you today?",
    "The weather is beautiful.",
    "I love learning languages.",
    "Books are important.",
    "Coffee is delicious."
]

# Reference translations (manually created for French)
# Note: In a real scenario, these would be professional human translations
reference_translations = [
    "Bonjour, comment allez-vous aujourd'hui?",
    "Le temps est magnifique.",
    "J'aime apprendre les langues.",
    "Les livres sont importants.",
    "Le café est délicieux."
]

# Get model translations
model_translations = []
for sentence in evaluation_sentences:
    translation = translator.translate_sentence(sentence)
    model_translations.append(translation)

print("\n1. BLEU Score Evaluation")
print("-" * 40)

# Calculate individual BLEU scores
smoothing = SmoothingFunction()
individual_scores = []

print("\nIndividual Sentence BLEU Scores:")
for i, (src, ref, pred) in enumerate(zip(evaluation_sentences, reference_translations, model_translations), 1):
    # Tokenize for BLEU calculation
    ref_tokens = ref.lower().split()
    pred_tokens = pred.lower().split()

    # Calculate BLEU score with smoothing for short sentences
    score = sentence_bleu([ref_tokens], pred_tokens,
                         weights=(0.25, 0.25, 0.25, 0.25),
                         smoothing_function=smoothing.method1)
    individual_scores.append(score)

    print(f"\nSentence {i}:")
    print(f"  Source: {src}")
    print(f"  Reference: {ref}")
    print(f"  Model Output: {pred}")
    print(f"  BLEU Score: {score:.4f}")

# Calculate corpus-level BLEU score
references = [[ref.lower().split()] for ref in reference_translations]
predictions = [pred.lower().split() for pred in model_translations]

corpus_bleu_score = corpus_bleu(references, predictions,
                                weights=(0.25, 0.25, 0.25, 0.25),
                                smoothing_function=smoothing.method1)

print("\n2. Overall Performance Metrics")
print("-" * 40)
print(f"\nAverage BLEU Score: {sum(individual_scores)/len(individual_scores):.4f}")
print(f"Corpus BLEU Score: {corpus_bleu_score:.4f}")

# Performance Analysis
print("\n3. Performance Analysis")
print("-" * 40)

avg_bleu = sum(individual_scores)/len(individual_scores)

print("\nBLEU Score Interpretation:")
print("  • 0.0 - 0.2: Poor translation quality")
print("  • 0.2 - 0.4: Moderate translation quality")
print("  • 0.4 - 0.6: Good translation quality")
print("  • 0.6 - 0.8: Very good translation quality")
print("  • 0.8 - 1.0: Excellent/near-perfect translation")

if avg_bleu < 0.2:
    quality = "Poor"
    analysis = "The model struggles with accurate translations. Consider using a different model or fine-tuning."
elif avg_bleu < 0.4:
    quality = "Moderate"
    analysis = "The model provides acceptable translations but with room for improvement."
elif avg_bleu < 0.6:
    quality = "Good"
    analysis = "The model performs well, producing generally accurate translations."
elif avg_bleu < 0.8:
    quality = "Very Good"
    analysis = "The model produces high-quality translations with minor differences from references."
else:
    quality = "Excellent"
    analysis = "The model produces near-perfect translations matching the reference closely."

print(f"\nModel Performance Rating: {quality}")
print(f"Analysis: {analysis}")

# Additional insights
print("\n4. Additional Insights")
print("-" * 40)

# Find best and worst performing translations
best_idx = individual_scores.index(max(individual_scores))
worst_idx = individual_scores.index(min(individual_scores))

print(f"\nBest Translation (BLEU: {individual_scores[best_idx]:.4f}):")
print(f"  Source: {evaluation_sentences[best_idx]}")
print(f"  Output: {model_translations[best_idx]}")

print(f"\nWorst Translation (BLEU: {individual_scores[worst_idx]:.4f}):")
print(f"  Source: {evaluation_sentences[worst_idx]}")
print(f"  Output: {model_translations[worst_idx]}")

# Summary statistics
print("\n5. Summary Statistics")
print("-" * 40)
print(f"Total sentences translated: {len(custom_dataset) + len(test_sentences) + len(evaluation_sentences)}")
print(f"Model used: {translator.model_name}")
print(f"Language pair: {translator.source_lang} → {translator.target_lang}")
print(f"Average BLEU score: {avg_bleu:.4f}")
print(f"Performance rating: {quality}")



def interactive_translation():
    """
    Interactive function for testing translations
    """
    print("\n" + "=" * 80)
    print("INTERACTIVE TRANSLATION MODE")
    print("=" * 80)
    print("Enter sentences to translate (type 'quit' to exit):")
    
    while True:
        sentence = input(f"\n{translator.source_lang}: ").strip()
        if sentence.lower() == 'quit':
            print("Exiting interactive mode.")
            break
        if sentence:
            translation = translator.translate_sentence(sentence)
            print(f"{translator.target_lang}: {translation}")

interactive_translation()
