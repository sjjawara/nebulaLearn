import re
import json
import os
from openai import AzureOpenAI
from agent1 import ingest_youtube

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

def classify_bloom(lecture_json: str) -> str:
    prompt = f"""
You are an expert educational psychologist trained in Bloom's Revised Taxonomy
and Cognitive Load Theory.

Here is a structured lecture transcript:
{lecture_json}

CRITICAL INSTRUCTIONS:
1. You MUST process the ENTIRE JSON array provided above. Do not stop early.
2. For EVERY single chunk in the input, you must generate a corresponding chunk in your output.
3. Do not summarize, truncate, or provide a "sample". 

For each chunk, classify it using Bloom's Revised Taxonomy:
- Remember: Recalling facts, definitions, terminology
- Understand: Explaining concepts, summarizing, interpreting
- Apply: Using knowledge to solve problems, demonstrate, calculate
- Analyze: Breaking down, comparing, differentiating relationships
- Evaluate: Justifying, critiquing, making judgments
- Create: Producing something new, designing, formulating

Also assess cognitive load for each chunk:
- Low: Straightforward, single concept, familiar territory
- Medium: Some complexity, builds on prior knowledge
- High: Dense terminology, abstract concepts, multiple ideas at once

Return JSON in this exact structure:
{{
  "title": "string",
  "duration": "string",
  "chunks": [
    {{
      "timestamp": "string",
      "topic": "string",
      "bloom_level": "string",
      "bloom_justification": "string",
      "cognitive_load": "string",
      "key_terms": ["string"]
    }}
  ]
}}

Return ONLY valid JSON. No markdown, no backticks, no trailing commas.
"""

    response = client.responses.create(
        model="gpt-5.4-mini",
        input=prompt,
        temperature=0.2
        # max_tokens removed here to prevent the TypeError!
    )

    # Repair the string before sending it to the next agent
    return repair_json_string(response.output_text)

if __name__ == "__main__":
    url = "https://www.youtube.com/watch?v=J7DzL2_Na80"
    print("Running Agent 1...")
    lecture_json = ingest_youtube(url)
    print("Running Agent 2...")
    bloom_result = classify_bloom(lecture_json)
    print(bloom_result)