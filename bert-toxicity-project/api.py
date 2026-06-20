from fastapi import FastAPI
from pydantic import BaseModel
from infer import predict

app = FastAPI()

class Request(BaseModel):
    text: str

@app.post("/predict")
def get_prediction(req: Request):

    prob_dict, top_class, top_score = predict(req.text)

    return {
        "probabilities": prob_dict,
        "top_class": top_class,
        "top_score": top_score
    }