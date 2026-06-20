import torch
from transformers import BertTokenizer
from model import ToxicModel

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

model = ToxicModel().to(device)
model.load_state_dict(torch.load("toxicity_model.pt", map_location=device))
model.eval()

def predict(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    input_ids      = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    with torch.no_grad():
        probs = torch.sigmoid(model(input_ids, attention_mask))[0].cpu().tolist()

    prob_dict  = {LABELS[i]: round(probs[i], 4) for i in range(len(LABELS))}
    top_class  = max(prob_dict, key=prob_dict.get)
    top_score  = prob_dict[top_class]

    return prob_dict, top_class, top_score

# TEST
probs, top_class, top_score = predict("you are an idiot")
print("Probabilities:", probs)
print("Top Class    :", top_class)
print("Top Score    :", top_score)