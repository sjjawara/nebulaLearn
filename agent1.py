import re
import json
import os
import requests
from openai import AzureOpenAI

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

def get_youtube_transcript(video_id: str) -> str:
    print(f"Fetching transcript for {video_id} via Supadata...")
    try:
        url = f"https://www.youtube.com/watch?v={video_id}"
        api_url = f"https://api.supadata.ai/v1/youtube/transcript?url={url}"
        headers = {"x-api-key": os.environ.get("SUPADATA_API_KEY", "").strip()}

        response = requests.get(api_url, headers=headers, timeout=30)
        response.raise_for_status()
        data = response.json()

        content = data.get("content", data)

        # Handle both raw list format and pre-formatted text
        if isinstance(content, list):
            formatted = ""
            for item in content:
                if isinstance(item, dict):
                    offset = item.get("offset", 0)
                    minutes = int(offset // 60000)
                    seconds = int((offset % 60000) // 1000)
                    text = item.get("text", "").strip()
                    if text:
                        formatted += f"[{minutes}:{seconds:02d}] {text}\n"
            return formatted if formatted else json.dumps(content)
        return json.dumps(content)

    except Exception as e:
        return f"Error fetching transcript: {e}"


CHUNK_PROMPT = """
You are an expert lecture transcription agent.
Analyze the following YouTube lecture transcript and return structured JSON.

CRITICAL INSTRUCTIONS:
1. You MUST process the ENTIRE transcript from the 0:00 mark to the very end.
2. Do not stop early. Do not summarize or provide a "sample".
3. Create a new chunk in the array for every topic change.
4. TIMESTAMP ACCURACY: Use the EXACT timestamp from the transcript text where the topic begins (e.g., "[14:37]"). DO NOT invent timestamps. DO NOT automatically increment. Extract the real time from the transcript.
5. Each chunk's text field should be a concise summary of what was said in that segment, not a verbatim transcript.
6. If the lecture contains a proof or worked example, create a dedicated chunk for it and label the topic clearly.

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

def ingest_youtube(url: str) -> str:
    video_id = url.split("v=")[-1].split("&")[0]
    print("Fetching transcript...")
    transcript = get_youtube_transcript(video_id)
    if "Error" in transcript:
        return transcript
    print("Sending to Azure OpenAI...")
    response = client.responses.create(
        model="gpt-5.4-mini",
        input=CHUNK_PROMPT.format(transcript=transcript),
        temperature=0.2
    )
    return repair_json_string(response.output_text)


def process_transcript(transcript: str, url: str) -> str:
    print("Processing pre-fetched transcript...")
    response = client.responses.create(
        model="gpt-5.4-mini",
        input=CHUNK_PROMPT.format(transcript=transcript),
        temperature=0.2
    )
    return repair_json_string(response.output_text)


if __name__ == "__main__":
    url = "https://www.youtube.com/watch?v=J7DzL2_Na80"
    result = ingest_youtube(url)
    print(result)