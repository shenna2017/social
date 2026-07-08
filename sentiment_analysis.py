"""
Simple Sentiment Analysis Program
Analyzes the emotional tone of text using TextBlob and VADER sentiment analysis
"""

from textblob import TextBlob
from nltk.sentiment import SentimentIntensityAnalyzer
import nltk

# Download required NLTK data (run once)
try:
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')


class SentimentAnalyzer:
    """Analyze sentiment of text using multiple methods"""
    
    def __init__(self):
        self.vader = SentimentIntensityAnalyzer()
    
    def analyze_textblob(self, text):
        """
        Analyze sentiment using TextBlob
        Returns polarity (-1 to 1) and subjectivity (0 to 1)
        """
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        if polarity > 0.1:
            sentiment = "Positive"
        elif polarity < -0.1:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"
        
        return {
            'method': 'TextBlob',
            'sentiment': sentiment,
            'polarity': round(polarity, 3),
            'subjectivity': round(subjectivity, 3)
        }
    
    def analyze_vader(self, text):
        """
        Analyze sentiment using VADER (Valence Aware Dictionary and sEntiment Reasoner)
        Better for social media and informal text
        """
        scores = self.vader.polarity_scores(text)
        compound = scores['compound']
        
        if compound >= 0.05:
            sentiment = "Positive"
        elif compound <= -0.05:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"
        
        return {
            'method': 'VADER',
            'sentiment': sentiment,
            'compound_score': round(compound, 3),
            'positive': round(scores['pos'], 3),
            'negative': round(scores['neg'], 3),
            'neutral': round(scores['neu'], 3)
        }
    
    def analyze(self, text):
        """Analyze text using both methods"""
        return {
            'text': text,
            'textblob': self.analyze_textblob(text),
            'vader': self.analyze_vader(text)
        }
    
    def batch_analyze(self, texts):
        """Analyze multiple texts"""
        return [self.analyze(text) for text in texts]


def print_results(result):
    """Pretty print sentiment analysis results"""
    print(f"\n📝 Text: {result['text']}")
    print("-" * 60)
    
    # TextBlob results
    tb = result['textblob']
    print(f"TextBlob Analysis:")
    print(f"  Sentiment: {tb['sentiment']} (Polarity: {tb['polarity']})")
    print(f"  Subjectivity: {tb['subjectivity']}")
    
    # VADER results
    vader = result['vader']
    print(f"VADER Analysis:")
    print(f"  Sentiment: {vader['sentiment']} (Compound: {vader['compound_score']})")
    print(f"  Positive: {vader['positive']} | Negative: {vader['negative']} | Neutral: {vader['neutral']}")


def main():
    """Main function with example usage"""
    analyzer = SentimentAnalyzer()
    
    # Example texts to analyze
    texts = [
        "I absolutely love this product! It's amazing!",
        "This is terrible and I hate it.",
        "The weather is nice today.",
        "I'm not sure how I feel about this.",
        "Best day ever! So excited and happy! 🎉",
        "Worst experience of my life. Very disappointed.",
    ]
    
    print("=" * 60)
    print("SENTIMENT ANALYSIS DEMO")
    print("=" * 60)
    
    results = analyzer.batch_analyze(texts)
    
    for result in results:
        print_results(result)
    
    # Interactive mode
    print("\n" + "=" * 60)
    print("INTERACTIVE MODE - Analyze your own text")
    print("=" * 60)
    
    while True:
        user_input = input("\nEnter text to analyze (or 'quit' to exit): ").strip()
        
        if user_input.lower() == 'quit':
            print("Goodbye!")
            break
        
        if not user_input:
            print("Please enter some text.")
            continue
        
        result = analyzer.analyze(user_input)
        print_results(result)


if __name__ == "__main__":
    main()
