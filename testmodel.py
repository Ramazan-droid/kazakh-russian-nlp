
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Model directory
MODEL_PATH = "./model"

# Select device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

# Load trained model and weights
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()

# Write any sentence here
test_sentence = "наверное да"

# Tokenize sentence
inputs = tokenizer(
    test_sentence,
    return_tensors="pt",
    truncation=True,
    padding=True,
    max_length=128
)

# Move inputs to device
inputs = {key: value.to(device) for key, value in inputs.items()}

# Prediction
with torch.no_grad():
    outputs = model(**inputs)
    probabilities = torch.softmax(outputs.logits, dim=1)
    predicted_class = torch.argmax(probabilities, dim=1).item()

# Get label
id2label = model.config.id2label
predicted_label = id2label[predicted_class]

print(f"\nSentence: {test_sentence}")
print(f"Predicted language: {predicted_label}")
print(f"Confidence: {probabilities[0][predicted_class].item() * 100:.2f}%")

# Show probabilities for all classes
print("\nAll probabilities:")
for i, probability in enumerate(probabilities[0]):
    print(f"{id2label[i]}: {probability.item() * 100:.2f}%")
