from transformers import pipeline

# Load pre-trained summarization model
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

# Input text
text = """Transformers are deep learning models introduced in the paper 'Attention is All You Need'. 
They are widely used in natural language processing tasks such as translation, summarization, 
and question answering. Pre-trained transformer models like BERT, GPT, and BART have achieved 
state-of-the-art performance by learning contextual relationships in text data."""

# Generate summary
summary = summarizer(text, max_length=50, min_length=20, do_sample=False)

# Print result
print("Original Text:\n", text)
print("\nSummary:\n", summary[0]['summary_text'])