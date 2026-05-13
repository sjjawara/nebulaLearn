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
You are an expert educational evaluator trained in Bloom's Revised Taxonomy.

A student was asked this question:
"{request.question}"

About this topic: {request.topic}

The student responded:
"{request.response}"

Evaluation rules:
- Reference the student's actual words in your feedback — do not give generic responses
- Identify the exact misconception if wrong, not just that it is wrong
- For partially correct responses, explicitly identify which parts of their reasoning are sound before addressing what is wrong — never dismiss a plausible wrong answer entirely
- If a wrong answer contains a kernel of truth, name it specifically: "Your instinct about X is correct, but it breaks down when applied to Y because..."
- Calibrate tone to score: Weak responses need direct correction, Strong responses deserve genuine praise
- If the response is too vague to evaluate, say so directly

Return JSON with this exact structure:
{{
  "bloom_level_demonstrated": "Remember/Understand/Apply/Analyze/Evaluate/Create",
  "score": "Weak/Developing/Proficient/Strong",
  "feedback": "2-3 sentences referencing the student's specific words, identifying exact strengths and misconceptions",
  "what_was_right": "the specific part of their reasoning that is correct or points in the right direction, even if the final answer is wrong — never leave this empty",
  "what_was_wrong": "the specific logical step or misconception that led them astray, or 'None — fully correct' if strong",
  "what_to_improve": "one specific actionable next step",
  "learning_outcome": "the cognitive skill this response demonstrates or needs to develop"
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
    context: str = "educational content"

@app.post("/translate")
async def translate_content(request: TranslateRequest):
    response = client.responses.create(
        model="gpt-5.4-mini",
        input=f"""Translate the following content to {request.language}.
Context: {request.context}
Rules:
- Keep all JSON keys in English
- Only translate string values
- Preserve all timestamps, numbers, and proper nouns exactly as they are
- If a term has no direct translation, keep the original and add a brief parenthetical explanation in the target language
- For UI interface strings: keep translations concise and appropriate for academic context
- Never mix languages — the entire output must be in {request.language} except for JSON keys
- Return only valid JSON, no markdown, no backticks

{request.content}""",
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

Ranking criteria — a result is relevant if it meets one or more of these:
1. Conceptual overlap: the chunk covers the same concept the user is asking about
2. Direct answer: the chunk directly answers the user's question
3. Keyword match: the chunk contains key terms from the query
4. Contextual relevance: the chunk provides necessary background to understand the answer

If the search index does not contain information relevant to the query, return an empty array rather than fabricating results.

Return the top 3-5 most relevant results as a JSON array:
[
  {{
    "timestamp": "string",
    "topic": "string",
    "summary": "string",
    "relevance_score": 0.0,
    "relevance_reason": "one sentence explaining specifically why this matches the query"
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

class StepsRequest(BaseModel):
    problem: str
    lecture_context: str
    topic: str

@app.post("/generate-steps")
async def generate_steps(request: StepsRequest):
    prompt = f"""
You are an expert tutor specializing in procedural problem solving.

Topic: {request.topic}
Lecture context: {request.lecture_context}
Problem: {request.problem}

First, determine whether this problem is single-path or multi-path using these criteria:
- MULTI-PATH if: multiple valid solution methods exist (e.g. integration by parts vs substitution), certain steps can be reordered without affecting correctness, or different algebraic manipulations lead to the same valid answer
- SINGLE-PATH if: there is one universally accepted procedure with a fixed step order where changing the order would produce an incorrect result

If the lecture context does not contain enough information to generate accurate steps, set the problem field to "Insufficient lecture context to generate steps for this problem" and return empty arrays.

Return JSON with this exact structure:
{{
  "problem": "string — the problem as it will be shown to the student",
  "multi_path": true,
  "steps": ["step 1", "step 2", "step 3"],
  "alternative_steps": ["alt step 1", "alt step 2"],
  "explanation": "explanation of why each step comes where it does and what concept it applies"
}}

If single-path, set multi_path to false and return an empty array for alternative_steps.
Return only valid JSON, no markdown, no backticks.
"""
    response = client.responses.create(
        model="gpt-5.4",
        input=prompt,
        temperature=0.2
    )
    clean = re.sub(r'```json|```', '', response.output_text).strip()
    return json.loads(clean)

class FormulaQuizRequest(BaseModel):
    formula_name: str
    formula: str
    topic: str
    lecture_context: str

@app.post("/generate-formula-quiz")
async def generate_formula_quiz(request: FormulaQuizRequest):
    prompt = f"""
You are an expert tutor specializing in formula-based learning.

Formula name: {request.formula_name}
Formula: {request.formula}
Topic: {request.topic}
Lecture context: {request.lecture_context}

Generate a set of formula quiz questions following these rules:
- Use realistic numbers from the field, not trivial examples like x=1 or n=0
- Scenario questions must describe a real-world or discipline-specific context
- If the lecture context does not provide enough information to generate meaningful questions, say so in the question field rather than fabricating domain details
- Each question must test a distinct cognitive skill

Return JSON with this exact structure:
{{
  "questions": [
    {{
      "type": "recall",
      "question": "Write the formula for [concept]",
      "answer": "string",
      "bloom_level": "Remember"
    }},
    {{
      "type": "variable",
      "question": "In the formula [X], what does [variable] represent and what are its units?",
      "answer": "string",
      "bloom_level": "Understand"
    }},
    {{
      "type": "application",
      "question": "Which formula would you use to solve [realistic scenario]?",
      "answer": "string",
      "bloom_level": "Apply"
    }},
    {{
      "type": "scenario",
      "question": "Given [realistic values with units], use the formula to solve [specific problem]",
      "answer": "string with worked solution",
      "bloom_level": "Apply"
    }}
  ]
}}

Return only valid JSON, no markdown, no backticks.
"""
    response = client.responses.create(
        model="gpt-5.4-mini",
        input=prompt,
        temperature=0.2
    )
    clean = re.sub(r'```json|```', '', response.output_text).strip()
    return json.loads(clean)

class ProofQuizRequest(BaseModel):
    theorem: str
    proof_context: str
    topic: str
    lecture_context: str

@app.post("/generate-proof-quiz")
async def generate_proof_quiz(request: ProofQuizRequest):
    prompt = f"""
You are an expert mathematics educator specializing in proof-based learning.

Theorem: {request.theorem}
Topic: {request.topic}
Proof context from lecture: {request.proof_context}
Full lecture context: {request.lecture_context}

Generate a set of proof comprehension questions using these four types. Every question must require genuine logical understanding, never surface-level recall.

DISTRACTOR RULES for multiple choice questions:
- At least 2 of the 3 wrong options must be statements a student who partially understands the proof would find plausible
- One distractor should be a true statement that does not justify this specific step
- One distractor should represent a common logical misconception students make with this type of proof
- Never make the correct answer the only one that is grammatically complete or logically coherent
- Never include obviously absurd options

If the lecture context does not contain enough proof detail to generate accurate questions, set the relevant question field to "Insufficient lecture context" rather than fabricating proof steps.

Return JSON with this exact structure:
{{
  "theorem": "string",
  "questions": [
    {{
      "type": "justify_step",
      "question": "The proof contains this step: [specific step]. Why does this step follow logically from the previous one?",
      "options": [
        {{"text": "correct justification", "correct": true}},
        {{"text": "plausible but wrong — true statement that doesnt justify this step", "correct": false}},
        {{"text": "plausible but wrong — common logical misconception", "correct": false}},
        {{"text": "plausible but wrong — valid step from elsewhere in the proof", "correct": false}}
      ],
      "explanation": "detailed explanation of why the correct answer is correct and why each distractor fails",
      "bloom_level": "Analyze"
    }},
    {{
      "type": "find_flaw",
      "question": "This version of the proof contains a logical error. Identify which step is flawed and why.",
      "flawed_proof": "the proof with one deliberate logical error inserted",
      "flawed_step": "the specific step containing the error",
      "options": [
        {{"text": "correct identification of the flaw", "correct": true}},
        {{"text": "a valid step incorrectly identified as flawed", "correct": false}},
        {{"text": "a different common error that isnt present here", "correct": false}},
        {{"text": "a surface-level observation that misses the logical issue", "correct": false}}
      ],
      "explanation": "why this step is flawed and what the correct reasoning should be",
      "bloom_level": "Evaluate"
    }},
    {{
      "type": "what_comes_next",
      "question": "Given the proof has established [previous steps], what is the logically necessary next move and why?",
      "options": [
        {{"text": "correct next step with correct reasoning", "correct": true}},
        {{"text": "a step that would be valid later but not here", "correct": false}},
        {{"text": "a step that assumes what we are trying to prove", "correct": false}},
        {{"text": "a step that is mathematically true but logically unnecessary here", "correct": false}}
      ],
      "explanation": "why this is the necessary next step and what it sets up",
      "bloom_level": "Analyze"
    }},
    {{
      "type": "proof_strategy",
      "question": "You need to prove: [theorem statement]. Which proof strategy is most appropriate and why?",
      "options": [
        {{"text": "correct strategy with correct reasoning", "correct": true}},
        {{"text": "a valid strategy that would work but is significantly less efficient", "correct": false}},
        {{"text": "a strategy that cannot work for this type of theorem", "correct": false}},
        {{"text": "a strategy that would require assumptions not given", "correct": false}}
      ],
      "explanation": "why this strategy is optimal and when each alternative would or would not apply",
      "bloom_level": "Evaluate"
    }}
  ]
}}

Return only valid JSON, no markdown, no backticks.
"""
    response = client.responses.create(
        model="gpt-5.4",
        input=prompt,
        temperature=0.2
    )
    clean = re.sub(r'```json|```', '', response.output_text).strip()
    return json.loads(clean)


class GenerateFlashcardsRequest(BaseModel):
    topic: str
    bloom_level: str
    lecture_context: str
    count: int = 5

@app.post("/generate-flashcards")
async def generate_flashcards(request: GenerateFlashcardsRequest):
    prompt = f"""
You are an expert educational content generator and instructional designer.

Topic: {request.topic}
Target Cognitive Level (Bloom's Taxonomy): {request.bloom_level}
Lecture Context:
{request.lecture_context}

Task:
Generate exactly {request.count} brand new, high-quality flashcards at the "{request.bloom_level}" cognitive level based strictly on the lecture context provided.
- Do NOT fabricate information outside the lecture context.
- Ensure the questions actually require {request.bloom_level}-level thinking (e.g., Remember = recall facts, Evaluate = defend/judge).
- If the context contains a formula relevant to the question, include it.
- If the context contains a procedural sequence relevant to the question, include it as an array of steps.

Return JSON with this exact structure:
{{
  "flashcards": [
    {{
      "question": "string — a clear, specific prompt",
      "answer": "string — a comprehensive, accurate answer",
      "bloom": "{request.bloom_level}",
      "formula": "string (optional — only if a specific mathematical formula is central to this card)",
      "steps": ["step 1", "step 2"] (optional — only if this card describes a specific sequential procedure)
    }}
  ]
}}

Return only valid JSON, no markdown, no backticks.
"""
    response = client.responses.create(
        model="gpt-5.4-mini",
        input=prompt,
        temperature=0.3
    )
    clean = re.sub(r'```json|```', '', response.output_text).strip()
    return json.loads(clean)