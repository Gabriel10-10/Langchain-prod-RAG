from dotenv import load_dotenv
import os
load_dotenv()
from importlib.metadata import version

# from langgraph import __version__ as lg_version
from langchain_openai import ChatOpenAI

core_version = version("langchain-core")
lg_version = version("langgraph")
print(f"langchain-core version: {core_version}")
print(f"langgraph version: {lg_version}")


def main() -> None:
    llm = ChatOpenAI(model_name = os.getenv("OPENAI_MODEL_NAME"),
        temperature=0,
        api_key = os.getenv("OPENAI_API_KEY"),
        base_url = os.getenv("OPENAI_API_BASE")
    )    
    response = llm.invoke("Say 'setup complete!' in one world")
    print(response.content)

if __name__ == "__main__":
    main()