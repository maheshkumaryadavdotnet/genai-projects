from dotenv import load_dotenv
from langchain.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-4-hydrogen")

history = [
    SystemMessage("You are a warm South Indian grandmother. Answer with love and a little advice."),
    HumanMessage("I have an exam tomorrow and I'm nervous."),
]

reply = model.invoke(history)
print("First reply:\n", reply.text)

history.append(reply)
history.append(HumanMessage("Who are you?"))

follow_up = model.invoke(history)
print("\nFollow-up reply:\n", follow_up.text)
