from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse

import os
import shutil
import cv2
print("OpenCV Version:", getattr(cv2, "__version__", "No version"))
print("OpenCV File:", getattr(cv2, "__file__", "No file"))
print("Cascade Exists:", hasattr(cv2, "CascadeClassifier"))

from PIL import Image
from google import genai
from textblob import TextBlob

from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

client = genai.Client(
    api_key=api_key
)
app = FastAPI(
    title="AI Meeting Analyzer",
    description="Meeting Analyzer using Gemini + OpenCV",
    version="1.0"
)

UPLOAD_FOLDER = "uploads"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

def detect_faces(image_path):

    image = cv2.imread(image_path)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30,30)
    )

    return len(faces)


def analyze_meeting(image_path):

    image = Image.open(image_path)

    prompt = """
You are an AI Meeting Analyzer.

Analyze this meeting image.

Generate:

1. Meeting Summary

2. Number of Participants

3. Overall Mood

4. Key Observations

5. Suggested Action Items

Keep the response professional.
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            prompt,
            image
        ]
    )

    return response.text

def analyze_sentiment(text):

    polarity = TextBlob(text).sentiment.polarity

    if polarity > 0:
        return "Positive"

    elif polarity < 0:
        return "Negative"

    else:
        return "Neutral"

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):

    try:

        # Save uploaded image
        file_path = os.path.join(
            UPLOAD_FOLDER,
            file.filename
        )

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Gemini Analysis
        meeting_summary = analyze_meeting(file_path)

        # Sentiment Analysis
        sentiment = analyze_sentiment(meeting_summary)

        # Result
        result = {
            "status": "Success",
            "sentiment": sentiment,
            "meeting_analysis": meeting_summary
        }

        return JSONResponse(content=result)

    except Exception as e:

        return JSONResponse(
            status_code=500,
            content={
                "status": "Error",
                "message": str(e)
            }
        )

@app.get("/")
def home():

    return {
        "message": "AI Meeting Analyzer Backend Running Successfully"
    }


if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "backend:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
