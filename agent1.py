import re
import json
import os
import requests
from openai import AzureOpenAI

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

def get_youtube_transcript(video_id: str) -> str:
    print(f"Fetching transcript for {video_id} via Supadata...")
    try:
        url = f"https://www.youtube.com/watch?v={video_id}"
        # 1. REMOVE &text=true so Supadata includes the timestamps!
        api_url = f"https://api.supadata.ai/v1/youtube/transcript?url={url}"
        headers = {"x-api-key": "sd_edec8f6fedd695966f25f6c5283ca21e"}

        response = requests.get(api_url, headers=headers, timeout=30)
        response.raise_for_status()
        data = response.json()

        # 2. Supadata now returns a list of dictionaries with text and time.
        # We convert that raw JSON data into a string so the LLM can read the timestamps.
        content = data.get("content", data)
        return json.dumps(content)
    except Exception as e:
        return f"Error fetching transcript: {e}"


def ingest_youtube(url: str) -> str:
    video_id = url.split("v=")[-1].split("&")[0]
    print("Fetching transcript...")
    transcript = get_youtube_transcript(video_id)
    if "Error" in transcript:
        return transcript

    print("Sending to Azure OpenAI...")
    prompt = f"""
You are an expert lecture transcription agent.
Analyze the following YouTube lecture transcript and return structured JSON.

CRITICAL INSTRUCTIONS:
1. You MUST process the ENTIRE transcript from the 0:00 mark to the very end. 
2. Do not stop early. Do not summarize or provide a "sample". 
3. Create a new chunk in the array for every topic change.
4. TIMESTAMP ACCURACY: You must use the EXACT timestamp that appears in the transcript text where the topic begins (e.g., "[14:37]"). DO NOT invent timestamps. DO NOT automatically increment by 2 minutes. Look at the transcript text and extract the real time.

The JSON must follow this exact structure:
{{
  "title": "string",
  "duration": "string",
  "chunks": [
    {{
      "timestamp": "string", 
      "text": "string",
      "topic": "string"
    }}
  ]
}}

Transcript to process:
{transcript}

Return ONLY valid JSON. No markdown, no backticks, no trailing commas.
"""
    response = client.responses.create(
        model="gpt-5.4-mini",
        input=prompt,
        temperature=0.2
        # max_tokens REMOVED here to fix the TypeError
    )
    return response.output_text


def process_transcript(transcript: str, url: str) -> str:
    print("Processing pre-fetched transcript...")
    prompt = f"""
You are an expert lecture transcription agent.
Analyze the following YouTube lecture transcript and return structured JSON.

CRITICAL INSTRUCTIONS:
1. You MUST process the ENTIRE transcript from the 0:00 mark to the very end. 
2. Do not stop early. Do not summarize or provide a "sample". 
3. Create a new chunk in the array for every topic change.
4. TIMESTAMP ACCURACY: You must use the EXACT timestamp that appears in the transcript text where the topic begins (e.g., "[14:37]"). DO NOT invent timestamps. DO NOT automatically increment by 2 minutes. Look at the transcript text and extract the real time.

The JSON must follow this exact structure:
{{
  "title": "string",
  "duration": "string",
  "chunks": [
    {{
      "timestamp": "string", 
      "text": "string",
      "topic": "string"
    }}
  ]
}}

Transcript to process:
{transcript}

Return ONLY valid JSON. No markdown, no backticks, no trailing commas.
"""
    response = client.responses.create(
        model="gpt-5.4-mini",
        input=prompt,
        temperature=0.2
        # max_tokens REMOVED here to fix the TypeError
    )
    return response.output_text


if __name__ == "__main__":
    url = "https://www.youtube.com/watch?v=J7DzL2_Na80"
    result = ingest_youtube(url)
    print(result)