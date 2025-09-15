import os
import io
from datetime import datetime
from typing import Optional
import tempfile

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlmodel import SQLModel, Field, create_engine, Session, select , desc
from google import genai
from PIL import Image
import speech_recognition as sr
from pydub import AudioSegment
from dotenv import load_dotenv


# --- Database Model ---
# Added a __tablename__ for clarity
class Message(SQLModel, table=True):
    #__tablename__ = "messages"
    id: Optional[int] = Field(default=None, primary_key=True)
    user_id: str
    message_type: str  # "text", "image", "audio"
    content: str
    response: str 
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# --- Database Setup ---
load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise ValueError("DATABASE_URL environment variable is not set.")

# Added connect_args for SQLite compatibility
engine = create_engine(DATABASE_URL, pool_pre_ping=True, pool_recycle=300)

def create_tables():
    SQLModel.metadata.create_all(engine)

def get_session():
    with Session(engine) as session:
        yield session

# --- FastAPI App ---
app = FastAPI(title="Hackathon Gemini Chatbot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Gemini API Configuration (Corrected) ---
#load_dotenv()
#GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
#if not GEMINI_API_KEY:
    #raise ValueError("GEMINI_API_KEY environment variable is not set.")

# The new, correct way to configure the API
client = genai.Client(api_key="Api key here")

# Initialize the models
#text_model = genai.GenerativeModel('gemini-pro')
#vision_model = genai.GenerativeModel('gemini-pro-vision')

# --- App Events ---
@app.on_event("startup")
def on_startup():
    create_tables()

# --- Endpoints ---
@app.get("/")
async def home():
    return {"message": "Gemini Hackathon Chatbot is running!"}

@app.post("/chat")
async def chat_text(
    message: str = Form(...),
    user_id: str = Form(default="hackathon_user"),
    session: Session = Depends(get_session)
):
    """Simple text chat"""
    try:
        # Generate response using the new API method
        response = client.models.generate_content(model="gemini-2.5-pro",contents=message)

        # Save to database
        db_message = Message(
            user_id=user_id,
            message_type="text",
            content=message,
            response=response.text or ""
        )
        session.add(db_message)
        session.commit()
        session.refresh(db_message) # Refresh to get the generated ID and timestamp

        return {
            "user_message": message,
            "bot_response": response.text or "",
            "timestamp": db_message.timestamp
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat/image")
async def chat_image(
    file: UploadFile = File(...),
    prompt: str = Form("What do you see in this image?"),
    user_id: str = Form(default="hackathon_user"),
    session: Session = Depends(get_session)
):
    """Image analysis"""
    try:
        # Read and process image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))

        # Generate response using the new API method
        response = client.models.generate_content( model="gemini-2.5-flash",contents=[prompt, image])

        # Save to database
        db_message = Message(
            user_id=user_id,
            message_type="image",
            content=f"Image: {file.filename} - Prompt: {prompt}",
            response=(response.text or "")[:100] 
        )
        session.add(db_message)
        session.commit()
        session.refresh(db_message)

        return {
            "filename": file.filename,
            "prompt": prompt,
            "bot_response": response.text or "",
            "timestamp": db_message.timestamp
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat/audio")
async def chat_audio(
    file: UploadFile = File(...),
    user_id: str = Form(default="hackathon_user"),
    session: Session = Depends(get_session)
):
    """Audio to text and chat"""
    temp_path = None
    wav_path = None
    try:
        # Save audio temporarily with a proper suffix
        suffix = os.path.splitext(file.filename or "")[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            content = await file.read()
            temp_file.write(content)
            temp_path = temp_file.name
        
        # Convert to WAV and transcribe
        audio = AudioSegment.from_file(temp_path)
        wav_path = temp_path + ".wav"
        audio.export(wav_path, format="wav")

        recognizer = sr.Recognizer()
        with sr.AudioFile(wav_path) as source:
            audio_data = recognizer.record(source)
            transcribed_text = recognizer.recognize_google(audio_data) # type: ignore

        # Generate response from transcribed text
        response = client.models.generate_content(model='gemini-2.5-flash',contents=transcribed_text)

        # Save to database
        db_message = Message(
            user_id=user_id,
            message_type="audio",
            content=f"Transcribed: {transcribed_text}",
            response=(response.text or "")[:100]
        )
        session.add(db_message)
        session.commit()
        session.refresh(db_message)

        return {
            "transcribed_text": transcribed_text,
            "bot_response": response.text or "",
            "timestamp": db_message.timestamp
        }
    except sr.UnknownValueError:
        raise HTTPException(status_code=400, detail="Google Speech Recognition could not understand the audio.")
    except sr.RequestError as e:
        raise HTTPException(status_code=500, detail=f"Could not request results from Google Speech Recognition service; {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Robust cleanup of temporary files
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        if wav_path and os.path.exists(wav_path):
            os.remove(wav_path)


@app.get("/history/{user_id}")
async def get_history(user_id: str, session: Session = Depends(get_session)):
    """Get chat history for a user"""
    statement = (
        select(Message)
        .where(Message.user_id == user_id)
        .order_by(desc(Message.timestamp))
        .limit(20)
    )
    messages = session.exec(statement).all()
    return {"user_id": user_id, "messages": messages}

@app.get("/health")
async def health_check():
    """Simple health check"""
    try:
        # Test with a simple generation
        client.models.generate_content(model='gemini-2.5-flash',contents="Hello")
        return {"status": "healthy", "gemini": "connected"}
    except Exception as e:
        # Return the specific error for better debugging
        return {"status": "unhealthy", "gemini": "disconnected", "error": str(e)}
