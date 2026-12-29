import torch

from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, attn_implementation="eager"
)

model = model.to("cpu").float()
model.eval()

inputs = tokenizer(
    ["What is the capital of France?"] * 2,
    ["Paris is the capital of France.", "Python is a programming language."],
    padding=True,
    truncation=True,
    return_tensors="pt",
)

print("Input IDs:", inputs["input_ids"])
print("Attention mask:", inputs["attention_mask"])

with torch.inference_mode():
    outputs = model(**inputs)

print("Logits:", outputs.logits)

print("Valid logits:", torch.isfinite(outputs.logits))
