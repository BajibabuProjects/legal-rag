import torch
import numpy as np

from sentence_transformers import CrossEncoder

model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", device="cpu")

# Force 32-bit floating-point precision
model.model.float()

# Disable training behavior
model.model.eval()

print("Model dtype:", next(model.model.parameters()).dtype)
print("Model device:", next(model.model.parameters()).device)

# Check model weights
invalid_parameters = []

for name, parameter in model.model.named_parameters():

    if not torch.isfinite(parameter).all():
        invalid_parameters.append(name)

print("Invalid parameters:", invalid_parameters)

pairs = [
    ("What is the capital of France?", "Paris is the capital of France."),
    ("What is the capital of France?", "Python is a programming language."),
]

with torch.inference_mode():

    scores = model.predict(pairs)

print("Scores:", scores)
print("Valid scores:", np.isfinite(scores))
