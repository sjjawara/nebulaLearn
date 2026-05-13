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