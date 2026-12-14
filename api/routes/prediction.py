from fastapi import APIRouter, HTTPException

from api.schemas.prediction import PredictionRequest
from src.prediction.predict import predict
from src.utils.exception import CustomException

router = APIRouter(prefix="/predict", tags=["Prediction"])


@router.post("/")
def predict_endpoint(request: PredictionRequest):
    try:
        return predict(request.symptoms)
    except CustomException as e:
        raise HTTPException(status_code=400, detail=str(e.__cause__))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))