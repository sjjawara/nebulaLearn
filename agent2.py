import os
from openai import AzureOpenAI
from agent1 import ingest_youtube

client = AzureOpenAI(
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_key=os.environ["AZURE_OPENAI_KEY"],
    api_version="2025-03-01-preview"
)

def classify_bloom(lecture_json: str) -> str:
    prompt = f"""
You are an expert educational psychologist trained in Bloom's Revised Taxonomy
and Cognitive Load Theory.

Here is a structured lecture transcript:
{lecture_json}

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

Return only valid JSON, no markdown, no backticks, no extra text.
"""

    response = client.responses.create(
        model="gpt-5.4-mini",
        input=prompt,
        temperature=0.1
    )
    return response.output_text

if __name__ == "__main__":
    url = "https://www.youtube.com/watch?v=J7DzL2_Na80"
    print("Running Agent 1...")
    lecture_json = ingest_youtube(url)
    print("Running Agent 2...")
    bloom_result = classify_bloom(lecture_json)
    print(bloom_result)