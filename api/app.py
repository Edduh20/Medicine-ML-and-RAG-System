from fastapi import FastAPI
from api.routes.health import router as health_router
from api.routes.prediction import router as prediction_router
from api.routes.rag import router as rag_router


app = FastAPI(
    title="DiagnosAI API",
    description="Disease Prediction and Medical RAG API",
    version="0.2.0"
)


app.include_router(health_router)
app.include_router(prediction_router)
app.include_router(rag_router)