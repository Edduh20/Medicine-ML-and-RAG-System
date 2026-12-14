from fastapi import APIRouter, HTTPException

from api.schemas.rag import RAGRequest
from src.rag.pipeline import answer_question
from src.utils.exception import CustomException

router = APIRouter(prefix="/answer_question", tags=["RAG"])


@router.post("/")
def answer_question_endpoint(request: RAGRequest):
    try:
        return answer_question(request.question)
    except CustomException as e:
        raise HTTPException(status_code=400, detail=str(e.__cause__))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))