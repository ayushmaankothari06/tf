from transformers import BertTokenizer, BertForSequenceClassification
import torch

# Load pre-trained BERT (fine-tuned for sentiment)
model_name = "nlptown/bert-base-multilingual-uncased-sentiment"
tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertForSequenceClassification.from_pretrained(model_name)

# Input text
text = "I really enjoyed this movie!"

# Tokenization (BERT step)
inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

# Forward pass through BERT
with torch.no_grad():
    outputs = model(**inputs)

# Get logits and prediction
logits = outputs.logits
predicted_class = torch.argmax(logits, dim=1).item()

print("Predicted class:", predicted_class)