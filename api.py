import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pipeline import build_pipeline

app = FastAPI()

# CORS MUST BE ADDED FIRST
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"status": "NebulaLearn API is running"}

class URLRequest(BaseModel):
    url: str

@app.post("/process")
async def process_lecture(request: URLRequest):
    pipeline = build_pipeline()
    result = pipeline.invoke({
        "url": request.url,
        "transcript": "", 
        "lecture_json": "",
        "bloom_json": "",
        "study_environment": "",
        "error": ""
    })
    if result["error"]:
        return {"error": result["error"]}
    # THIS WAS THE BROKEN LINE:
    return {"data": result["study_environment"]}

class TranscriptRequest(BaseModel):
    url: str
    transcript: str

@app.post("/process-with-transcript")
async def process_with_transcript(request: TranscriptRequest):
    pipeline = build_pipeline()
    result = pipeline.invoke({
        "url": request.url,
        "transcript": request.transcript, 
        "lecture_json": "",
        "bloom_json": "",
        "study_environment": "",
        "error": ""
    })
    if result["error"]:
        return {"error": result["error"]}
    return {"data": result["study_environment"]}