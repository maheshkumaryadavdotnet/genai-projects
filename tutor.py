from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-4-hydrogen",
    max_tokens=800,
    timeout=60,
    max_retries=2,
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert {subject} instructor for {level} students. "
        "Always answer in {language}. "
        'End your reply with a JSON summary formatted like {{"topic": "...", "difficulty": "..."}}.',
    ),
    ("human", "Explain {topic} with a real-world example."),
])

messages = prompt.invoke({
    "subject": "chemistry",
    "level": "beginner",
    "language": "Telugu",
    "topic": "catalyst",
})

response = model.invoke(messages)
print(response.content)