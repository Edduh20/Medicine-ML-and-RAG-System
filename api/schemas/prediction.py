from pydantic import BaseModel


class PredictionRequest(BaseModel):
    symptoms: str