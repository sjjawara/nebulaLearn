import os
import requests
from openai import AzureOpenAI

client = AzureOpenAI(
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_key=os.environ["AZURE_OPENAI_KEY"],
    api_version="2025-03-01-preview"
)

# agent1.py

def get_youtube_transcript(video_id: str) -> str:
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        from youtube_transcript_api.proxies import WebshareProxyConfig

        # Correct initialization without the extra comment break
        ytt_api = YouTubeTranscriptApi(
            proxy_config=WebshareProxyConfig(
                proxy_username=os.environ["WEBSHARE_USERNAME"],
                proxy_password=os.environ["WEBSHARE_PASSWORD"]
            )
        )

        # Ensure these lines follow directly
        fetched_transcript = ytt_api.fetch(video_id)
        transcript_list = fetched_transcript.to_raw_data()

        formatted_transcript = ""
        for t in transcript_list:
            minutes = int(t['start'] // 60)
            seconds = int(t['start'] % 60)
            formatted_transcript += f"[{minutes}:{seconds:02d}] {t['text']} \n"
        return formatted_transcript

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

Transcript:
{transcript}

Return only valid JSON, no markdown, no backticks, no extra text.
"""
    response = client.responses.create(
        model="gpt-5.4-mini",
        input=prompt,
        temperature=0.2
    )
    return response.output_text

if __name__ == "__main__":
    url = "https://www.youtube.com/watch?v=J7DzL2_Na80"
    result = ingest_youtube(url)
    print(result)

def process_transcript(transcript: str, url: str) -> str:
    print("Processing pre-fetched transcript...")
    prompt = f"""
You are an expert lecture transcription agent.
Analyze the following YouTube lecture transcript and return structured JSON.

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

Transcript:
{transcript}

Return only valid JSON, no markdown, no backticks, no extra text.
"""
    response = client.responses.create(
        model="gpt-5.4-mini",
        input=prompt,
        temperature=0.2
    )
    return response.output_text