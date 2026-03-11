from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from main import run_research

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def serve_ui():
    return FileResponse("index.html")

# @app.get("/")
# def home():
#     return {"message": "AI Research API is running"}

class QueryRequest(BaseModel):
    query: str

@app.post("/research")
def research(data: QueryRequest):
    result = run_research(data.query)
    return result