import os
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from google import genai
from google.genai import types
from fastapi import HTTPException
load_dotenv()

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")  # check AI Studio for the latest model name

# --- Tools: plain Python functions with type hints + docstrings ---
def get_weather(city: str) -> dict:
    """Get the current weather for a city."""
    # Replace with a real API call
    return {"city": city, "temp_c": 30, "condition": "Sunny"}

def add_numbers(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b

config = types.GenerateContentConfig(
    system_instruction="You are a helpful assistant. Use tools when they help.",
    tools=[get_weather, add_numbers],  # SDK calls them automatically
)

app = FastAPI()
sessions = {}  # in-memory chat history (resets on restart)

class ChatRequest(BaseModel):
    session_id: str
    message: str

@app.get("/")
def health():
    return {"status": "ok"}

@app.post("/chat")
def chat(req: ChatRequest):
    try:
        if req.session_id not in sessions:
            sessions[req.session_id] = client.chats.create(model=MODEL, config=config)
        response = sessions[req.session_id].send_message(req.message)
        return {"reply": response.text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")