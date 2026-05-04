import os
from openai import AzureOpenAI

client = AzureOpenAI(
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_key=os.environ["AZURE_OPENAI_KEY"],
    api_version="2025-03-01-preview"
)

response = client.responses.create(
    model="gpt-5.4-mini",
    input="What is Bloom's Revised Taxonomy? Answer in 2 sentences."
)

print(response.output_text)
