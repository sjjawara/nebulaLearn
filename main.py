import os
from google import genai
from google.genai import types
from youtube_transcript_api import YouTubeTranscriptApi
from pydantic import BaseModel

# 1. Define your desired JSON structure using Pydantic
class Chunk(BaseModel):
    timestamp: str
    text: str
    topic: str

class LectureSummary(BaseModel):
    title: str
    duration: str
    chunks: list[Chunk]

# 2. Function to grab the transcript from YouTube
def get_youtube_transcript(video_id: str) -> str:
    try:
        # 1. Initialize the API client
        ytt_api = YouTubeTranscriptApi()

        # 2. Fetch the transcript object using the new method
        fetched_transcript = ytt_api.fetch(video_id)

        # 3. Convert it back to the raw list of dictionaries our loop expects
        transcript_list = fetched_transcript.to_raw_data()

        # Combine it into one large block of text with approximate timestamps
        formatted_transcript = ""
        for t in transcript_list:
            # Convert seconds to minutes:seconds
            minutes = int(t['start'] // 60)
            seconds = int(t['start'] % 60)
            formatted_transcript += f"[{minutes}:{seconds:02d}] {t['text']} \n"

        return formatted_transcript
    except Exception as e:
        return f"Error fetching transcript: {e}"

# 3. Main processing function
def ingest_youtube(url: str) -> str:
    # Extract the video ID from the URL
    video_id = url.split("v=")[-1].split("&")[0]

    print("Fetching transcript...")
    transcript = get_youtube_transcript(video_id)

    if "Error" in transcript:
        return transcript

    print("Sending to Gemini...")
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

    prompt = f"""
    You are an expert lecture transcription agent.
    Analyze the following YouTube lecture transcript and return structured JSON.

    Transcript:
    {transcript}
    """

    # Enforce the JSON schema using GenerateContentConfig
    response = client.models.generate_content(
        model="gemini-1.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=LectureSummary,
            temperature=0.2 # Lower temperature for more analytical/factual extraction
        )
    )

    return response.text or ""

# 4. Run the code
url = "https://www.youtube.com/watch?v=J7DzL2_Na80"
result = ingest_youtube(url)
print(result)