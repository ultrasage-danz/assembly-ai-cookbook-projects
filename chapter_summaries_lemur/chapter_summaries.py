import assemblyai as aai
import os
from dotenv import load_dotenv

load_dotenv()
aai.settings.api_key = os.getenv("ASSEMBLYAI_API_KEY")
transcriber = aai.Transcriber()

transcript = transcriber.transcribe(
    "https://github.com/AssemblyAI-Examples/audio-examples/raw/main/20230607_me_canadian_wildfires.mp3"
)

paragraphs = transcript.get_paragraphs()
combined_paragraphs = []
step = 2  # Adjust as needed if you want combined paragraphs to be shorter or longer in length.

# Combine paragraphs into groups, finding the appropriate timestamps and combining all their text into one string.
for i in range(0, len(paragraphs), step):
    paragraph_group = paragraphs[i : i + step]
    start = paragraph_group[0].start
    end = paragraph_group[-1].end
    text = ""
    for paragraph in paragraph_group:
        text += f"{paragraph.text} "
    combined_paragraphs.append(f"Paragraph: {text} Start: {start} End: {end}")

results = []

for paragraph in combined_paragraphs:
    result = aai.Lemur().task(
        prompt="Summarize this text as a whole and provide start and end timestamps.",
        input_text=paragraph,
        final_model=aai.LemurModel.claude3_5_sonnet,
    )
    results.append(result.response)

for result in results:
    print(f"{result}\n")
