
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

MODEL_NAME = "microsoft/codebert-base"

print("Loading model... (first run may take time)")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

def analyze_code(code):
    inputs = tokenizer(code, return_tensors="pt", truncation=True, padding=True)
    outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=1)

    bug_probability = probs[0][1].item()

    if bug_probability > 0.5:
        print("⚠️ Possible bug detected")
    else:
        print("✅ Code looks clean")

    print("Bug probability:", round(bug_probability,3))


if __name__ == "__main__":
    print("Enter your code (finish with empty line):")

    lines = []
    while True:
        line = input()
        if line == "":
            break
        lines.append(line)

    code = "\n".join(lines)

    analyze_code(code)
