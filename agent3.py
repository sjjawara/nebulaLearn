import re
import json
import os
from openai import AzureOpenAI
from agent1 import ingest_youtube
from agent2 import classify_bloom

def repair_json_string(raw_str: str) -> str:
    clean_str = re.sub(r'```json|```', '', raw_str).strip()
    clean_str = re.sub(r',\s*([\]}])', r'\1', clean_str)
    start_index = clean_str.find('{')
    end_index = clean_str.rfind('}')
    if start_index != -1 and end_index != -1:
        clean_str = clean_str[start_index:end_index+1]
    return clean_str

client = AzureOpenAI(
    azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT", "").strip(),
    api_key=os.environ.get("AZURE_OPENAI_KEY", "").strip(),
    api_version="2025-03-01-preview"
)

def generate_study_environment(bloom_json: str) -> str:
    prompt = f"""
You are an expert study environment designer trained in Bloom's Revised Taxonomy,
Cognitive Load Theory, and evidence-based learning science.

Here is a Bloom-classified lecture transcript:
{bloom_json}

CRITICAL INSTRUCTIONS:
1. You MUST process the ENTIRE JSON array provided above. Do not stop early.
2. Your outline and search index must cover the ENTIRE duration of the lecture from start to finish.
3. Do not summarize, truncate, or provide a "sample" of the JSON structure.
4. For chunks marked contains_proof: true, generate at least one flashcard that tests the logical structure of the proof, not just its conclusion.
5. For chunks marked cognitive_load: High, ensure the search index entry includes extra keywords a struggling student might use.

Generate a complete student study environment with:

1. OUTLINE: A timestamped outline. Each item includes timestamp, topic, bloom_level, cognitive_load, and a contains_proof flag. Students use this to navigate the lecture.

2. SUMMARIES at three depths:
   - ninety_seconds: 3-4 sentence executive summary. Only the highest-order concepts. Written for a student with 90 seconds before an exam.
   - five_minutes: Detailed multi-paragraph summary. Break into short paragraphs of 3-4 sentences each. Cover all major topics and how they connect. Never one long unbroken paragraph.
   - full: A comprehensive section-by-section reconstruction. Use plain text 
     headers formatted as "SECTION: Topic Name" — do not use markdown hashtags 
     or any markdown formatting. Separate sections with a blank line. Include 
     the cognitive load reason for high-load sections in parentheses so students 
     know where to slow down. Write in clear prose paragraphs.

3. KEY TAKEAWAYS: 5-7 insight sentences drawn from Analyze and Evaluate level chunks. Each takeaway must explain WHY a concept matters, not just WHAT it is. Frame each as something the student should be able to explain to someone else.

4. LECTURE PROFILE:
   - dominant_bloom_level: the level that appears most frequently
   - bloom_distribution: percentage of chunks at each level
   - has_proof_content: true if any chunk has contains_proof set to true
   - recommended_approach: 2-3 sentences on how to tackle studying this lecture based on its profile

5. FLASHCARDS: Generate flashcards using this formula:
   - Under 20 minutes of lecture: 10-15 cards
   - 20-45 minutes: 15-25 cards
   - 45-75 minutes: 25-35 cards
   - Over 75 minutes: 35-45 cards
   - Never fewer than 15, never more than 45
   - Generate one flashcard per significant chunk minimum
   - Distribute proportionally across Bloom's levels present in the lecture
     For example: if 40% of chunks are Understand level, approximately 40%
     of flashcards should be Understand level
   - For chunks marked contains_proof: true, generate at least one flashcard
     that tests the logical structure of the proof, not just its conclusion
   - Each card must include the source timestamp

6. SEARCH INDEX: For each chunk, create a search entry with keywords a student might type. For high cognitive load chunks, include additional keywords a confused or struggling student might use. Include a question field — what question does this chunk directly answer?

Return JSON in this exact structure:
{{
  "title": "string",
  "lecture_profile": {{
    "dominant_bloom_level": "string",
    "bloom_distribution": {{
      "Remember": 0,
      "Understand": 0,
      "Apply": 0,
      "Analyze": 0,
      "Evaluate": 0,
      "Create": 0
    }},
    "has_proof_content": false,
    "recommended_approach": "string"
  }},
  "key_takeaways": ["string"],
  "outline": [
    {{
      "timestamp": "string",
      "topic": "string",
      "bloom_level": "string",
      "cognitive_load": "string",
      "cognitive_load_reason": "string",
      "contains_proof": false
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
      "summary": "string",
      "answers_question": "string"
    }}
  ]
}}

Return ONLY valid JSON. No markdown, no backticks, no extra text, no trailing commas.
"""

    response = client.responses.create(
        model="gpt-5.4",
        input=prompt,
        temperature=0.3
    )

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