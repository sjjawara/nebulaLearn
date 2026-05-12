import re
import json
import os
from openai import AzureOpenAI
from agent1 import ingest_youtube
from agent2 import classify_bloom

def repair_json_string(raw_str: str) -> str:
    # 1. Strip markdown code blocks if the model included them
    clean_str = re.sub(r'```json|```', '', raw_str).strip()

    # 2. Fix trailing commas before closing braces/brackets
    clean_str = re.sub(r',\s*([\]}])', r'\1', clean_str)

    # 3. Ensure no leading/trailing conversational text exists
    start_index = clean_str.find('{')
    end_index = clean_str.rfind('}')
    if start_index != -1 and end_index != -1:
        clean_str = clean_str[start_index:end_index+1]

    return clean_str

# Use .strip() to clean the environment variables automatically
client = AzureOpenAI(
    azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT", "").strip(),
    api_key=os.environ.get("AZURE_OPENAI_KEY", "").strip(),
    api_version="2025-03-01-preview"
)

def generate_study_environment(bloom_json: str) -> str:
    prompt = f"""
You are an expert study environment designer trained in Bloom's Revised Taxonomy
and Cognitive Load Theory.

Here is a Bloom-classified lecture transcript:
{bloom_json}

CRITICAL INSTRUCTIONS:
1. You MUST process the ENTIRE JSON array provided above. Do not stop early.
2. Your outline and search index must cover the ENTIRE duration of the lecture from start to finish.
3. Do not summarize, truncate, or provide a "sample" of the JSON structure. 
4. You must generate exactly 15-20 flashcards spanning the entire video.

Generate a complete student study environment with:

1. OUTLINE: A timestamped outline of the lecture. Each item should include
   the timestamp, topic, bloom_level, and cognitive_load. Students can use
   this to jump to specific moments.

2. SUMMARIES at three depths:
   - ninety_seconds: A 3-4 sentence executive summary of the entire lecture.
     Focus only on the highest-level concepts.
   - five_minutes: A detailed paragraph summary covering all major topics
     and how they connect.
   - full: A comprehensive section-by-section summary that a student could
     use to reconstruct the lecture without watching it.

3. FLASHCARDS: Generate 15-20 flashcards. Calibrate them to Bloom's levels:
   - Remember chunks → definition/recall cards
   - Understand chunks → explanation cards
   - Apply chunks → worked example cards
   - Analyze chunks → comparison/relationship cards
   - Each card must include the source timestamp.

4. SEARCH INDEX: For each chunk, create a search entry with keywords a
   student might type to find that moment. Think about what questions
   a student would ask that this chunk answers.

Return JSON in this exact structure:
{{
  "title": "string",
  "outline": [
    {{
      "timestamp": "string",
      "topic": "string",
      "bloom_level": "string",
      "cognitive_load": "string"
    }}
  ],
  "summaries": {{
    "ninety_seconds": "string",
    "five_minutes": "string",
    "full": "string"
  }},
  "flashcards": [
    {{
      "question": "string",
      "answer": "string",
      "bloom_level": "string",
      "timestamp": "string"
    }}
  ],
  "search_index": [
    {{
      "timestamp": "string",
      "topic": "string",
      "keywords": ["string"],
      "summary": "string"
    }}
  ]
}}

Return ONLY valid JSON. No markdown, no backticks, no extra text, no trailing commas.
"""

    response = client.responses.create(
        model="gpt-5.4", # Upgraded to Flagship model for massive generation tasks
        input=prompt,
        temperature=0.4 # Slightly higher temp for better summary writing
    )

    # Repair the massive JSON payload before sending it to the frontend
    return repair_json_string(response.output_text)

if __name__ == "__main__":
    url = "https://www.youtube.com/watch?v=J7DzL2_Na80"
    print("Agent 1: Fetching transcript...")
    lecture_json = ingest_youtube(url)
    print("Agent 2: Classifying with Bloom's Taxonomy...")
    bloom_json = classify_bloom(lecture_json)
    print("Agent 3: Generating study environment...")
    study_env = generate_study_environment(bloom_json)
    print(study_env)