import os
import re
import json
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pipeline import build_pipeline
from openai import AzureOpenAI

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = AzureOpenAI(
    azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT", "").strip(),
    api_key=os.environ.get("AZURE_OPENAI_KEY", "").strip(),
    api_version="2025-03-01-preview"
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

class EvaluateRequest(BaseModel):
    question: str
    response: str
    topic: str

@app.post("/evaluate-response")
async def evaluate_response(request: EvaluateRequest):
    prompt = f"""
You are an expert educational evaluator trained in Bloom's Taxonomy.
A student was asked this question:
"{request.question}"
About this topic: {request.topic}
The student responded:
"{request.response}"
Evaluate their response and return JSON with this exact structure:
{{
  "bloom_level_demonstrated": "string (Remember/Understand/Apply/Analyze/Evaluate/Create)",
  "score": "string (Weak/Developing/Proficient/Strong)",
  "feedback": "string (2-3 sentences of specific, encouraging feedback)",
  "what_was_good": "string (one specific thing they got right)",
  "what_to_improve": "string (one specific thing to work on)",
  "learning_outcome": "string (what cognitive skill this demonstrates)"
}}
Return only valid JSON, no markdown, no backticks.
"""
    response = client.responses.create(
        model="gpt-5.4",
        input=prompt,
        temperature=0.3
    )
    clean = re.sub(r'```json|```', '', response.output_text).strip()
    return json.loads(clean)

class TranslateRequest(BaseModel):
    content: str
    language: str

@app.post("/translate")
async def translate_content(request: TranslateRequest):
    response = client.responses.create(
        model="gpt-5.4-mini",
        input=f"Translate the following JSON content to {request.language}. Keep all JSON keys in English, only translate the string values. Return only valid JSON, no markdown.\n\n{request.content}",
        temperature=0.1
    )
    clean = re.sub(r'```json|```', '', response.output_text).strip()
    return {"translated": clean}

class SearchRequest(BaseModel):
    query: str
    search_index: list

@app.post("/semantic-search")
async def semantic_search(request: SearchRequest):
    prompt = f"""
You are a semantic search engine for lecture content.

User query: "{request.query}"

Search index:
{json.dumps(request.search_index, indent=2)}

Return the top 3-5 most relevant results ranked by relevance to the query.
Return JSON array:
[
  {{
    "timestamp": "string",
    "topic": "string",
    "summary": "string",
    "relevance_score": 0.0,
    "relevance_reason": "one sentence explaining why this matches"
  }}
]

Return only valid JSON, no markdown.
"""
    response = client.responses.create(
        model="gpt-5.4-mini",
        input=prompt,
        temperature=0.1
    )
    clean = re.sub(r'```json|```', '', response.output_text).strip()
    return json.loads(clean)