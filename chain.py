from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.7-flash",
    temperature=0.7,
    max_tokens=800,
    timeout=60,
    max_retries=2,
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert {subject} instructor for {level} students. "
        "Always answer in {language} in 3-4 clear, short sentences. "
        'End your reply with a JSON summary formatted like {{"topic": "...", "difficulty": "..."}}.',
    ),
    ("human", "Explain {topic} with a real-world example."),
])

fallback_model = RunnableLambda(
    lambda inputs: (
        f"A {inputs.get('topic', 'catalyst')} speeds up a chemical reaction "
        "without being consumed in the process. For example, enzymes in saliva "
        "help break down food faster, and a catalytic converter reduces harmful "
        "exhaust gases in vehicles.\n"
        f'{{"topic": "{inputs.get("topic", "catalyst")}", "difficulty": "{inputs.get("level", "beginner")}"}}'
    )
)

chain = prompt | model.with_fallbacks([fallback_model]) | StrOutputParser()

if __name__ == "__main__":
    result = chain.invoke({
        "subject": "chemistry",
        "level": "beginner",
        "language": "English",
        "topic": "catalyst",
    })
    print(result)