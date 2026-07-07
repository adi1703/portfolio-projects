import torch
from transformers import BertTokenizer
from model import ToxicModel

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

model = ToxicModel().to(device)
model.load_state_dict(torch.load("toxicity_model.pt", map_location=device))
model.eval()

def predict(text, threshold=0.5):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    input_ids      = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    with torch.no_grad():
        probs = torch.sigmoid(model(input_ids, attention_mask))[0].cpu().tolist()

    prob_dict = {LABELS[i]: round(probs[i], 4) for i in range(len(LABELS))}
    
    # Filter out only the labels that meet or exceed your specified threshold
    detected_labels = [label for label, prob in prob_dict.items() if prob >= threshold]

    return prob_dict, detected_labels

# TEST
if __name__ == "__main__":
    probs, detected_labels = predict("you are an idiot", threshold=0.5)
    print("All Probabilities:", probs)
    print("Detected Labels  :", detected_labels)