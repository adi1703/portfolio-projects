from fastapi import FastAPI
from pydantic import BaseModel
from infer import predict

app = FastAPI()

class Request(BaseModel):
    text: str
    threshold: float = 0.5  # Defaults to 0.5 if not provided in the JSON body

@app.post("/predict")
def get_prediction(req: Request):

    prob_dict, detected_labels = predict(req.text, threshold=req.threshold)

    return {
        "probabilities": prob_dict,
        "detected_labels": detected_labels
    }