import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")

print("HF_TOKEN FOUND:", HF_TOKEN is not None)

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=HF_TOKEN
)

STYLE_PROMPTS = {
    "tabloid": "sensational tabloid style",
    "partisan blog": "partisan political blog style",
    "clickbait": "clickbait style",
    "satirical": "satirical style",
}


def generate_fake_article(topic, style="tabloid"):

    prompt = f"""
Write a fabricated fake news article.

Topic: {topic}

Style: {STYLE_PROMPTS.get(style, style)}

Requirements:
- First line must be a headline
- Then write 2-3 short paragraphs
- Make it sound realistic
- Output only the article
"""

    try:

        response = client.chat.completions.create(
            model="Qwen/Qwen2.5-7B-Instruct",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.9,
            max_tokens=400
        )

        article = response.choices[0].message.content

        return article.strip()

    except Exception as e:
        raise Exception(f"HuggingFace generation failed: {e}")