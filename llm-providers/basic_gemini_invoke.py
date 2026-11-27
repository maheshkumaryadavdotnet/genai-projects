from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-4-hydrogen")
response = model.invoke("the capital of india is?")
print(response.text)
