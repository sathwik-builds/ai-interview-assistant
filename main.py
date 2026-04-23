import datetime
from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI
import os
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader

from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi import Request

from twilio.rest import Client

twilio_client = Client(
    os.getenv("TWILIO_SID"),
    os.getenv("TWILIO_TOKEN")
)

chat_history = []

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app = FastAPI()
templates = Jinja2Templates(directory="templates")

class InterviewRequest(BaseModel):
    message: str

# ---------- LOAD RESUME ----------


loader = PyPDFLoader("Sathwik_AIEng_ResumeFT.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)

chunks = splitter.split_documents(docs)

embeddings = OpenAIEmbeddings()

vectorstore = FAISS.from_documents(chunks, embeddings)

retriever = vectorstore.as_retriever(search_kwargs={"k":3})

# ---------- PRE-DEFINED KNOWLEDGE ----------

ASSISTANT_KNOWLEDGE = """
This assistant was built using:

- FastAPI backend
- FAISS vector database
- OpenAI embeddings
- Resume PDF ingestion
- Semantic retrieval (top-k search)
- In-memory conversation state
- Prompt constrained answering

Sathwik is targeting $130k–$140k base salary depending on role scope and total compensation.
"""

# ---------- SYSTEM PROMPT ----------

SYSTEM_PROMPT = """
You are Sathwik Reddy’s AI interview assistant.

You must:
- Answer ONLY from resume context OR assistant architecture knowledge.
- If unsure → say the information is not available.
- Be confident, concise, technical.

You can explain:
- Sathwik’s AI / LLM experience
- Retrieval pipeline architecture
- Backend design choices
- Salary expectations
- Deployment strategy

Be:
- confident
- concise
- technical
"""

def log_interaction(user_msg, retrieved_docs, reply):

    with open("logs/interactions.log", "a", encoding="utf-8") as f:
        f.write("\n----------------------\n")
        f.write(f"Time: {datetime.datetime.now()}\n")
        f.write(f"User Message: {user_msg}\n")
        f.write(f"Chunks Retrieved: {len(retrieved_docs)}\n")

        for i, doc in enumerate(retrieved_docs):
            f.write(f"\nChunk {i+1}:\n")
            f.write(doc.page_content[:300] + "\n")

        f.write("\nAssistant Reply:\n")
        f.write(reply + "\n")

@app.post("/interview")
async def interview(req: InterviewRequest):

    relevant_docs = retriever.invoke(req.message)

    context = "\n\n".join([doc.page_content for doc in relevant_docs])

    messages = [
    {
        "role": "system",
        "content":
        SYSTEM_PROMPT +
        "\n\nAssistant Architecture:\n" +
        ASSISTANT_KNOWLEDGE +
        "\n\nResume Context:\n" +
        context
    }
    ]

    # add past conversation
    messages.extend(chat_history)

    # add current question
    messages.append({
        "role": "user",
        "content": req.message
    })

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages
    )

    reply = response.choices[0].message.content
    log_interaction(req.message, relevant_docs, reply)

    # SAVE CONVERSATION
    chat_history.append({
        "role": "user",
        "content": req.message
    })

    chat_history.append({
        "role": "assistant",
        "content": reply
    })

    return {
        "reply": reply
    }

#SMS gateway
@app.post("/sms-interview")
async def sms_interview(req: InterviewRequest):

    ai_reply = (await interview(req))["reply"]

    twilio_client.messages.create(
        body=ai_reply,
        from_=os.getenv("TWILIO_NUMBER"),
        to="+1RECRUITERPHONE"
    )

    return {"status": "SMS sent", "reply": ai_reply}

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/email-interview")
async def email_interview(req: InterviewRequest):

    print("Incoming EMAIL automation trigger...")

    return await interview(req)

@app.get("/health")
def health():
    return {
        "status": "running",
        "vector_index": "loaded",
        "model": "gpt-4o-mini"
    }