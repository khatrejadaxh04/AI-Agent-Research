from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from tools import search_tool, wiki_tool, save_tool
import os
import json

load_dotenv()

class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]

api_key = os.environ["GOOGLE_API_KEY"]

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)

parser = PydanticOutputParser(pydantic_object=ResearchResponse)
agent = create_agent(
    model=llm,
    tools=[search_tool, wiki_tool, save_tool],
    system_prompt="""
You are a research assistant.
Use the available tools when needed.
Return ONLY valid JSON in this format:

{
 "topic": "",
 "summary": "",
 "sources": [],
 "tools_used": []
}
Note: Always save the result using save_tool 
"""
)

def extract_json(response):

    for msg in response["messages"]:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for call in msg.tool_calls:
                if call["name"] == "save_tool":
                    json_str = call["args"]["data"]
                    return json.loads(json_str)

    return None

def run_research(query: str):
    # query = input("What can I help you research? ")
    raw = None
    try:
        raw = agent.invoke(
            {"messages": [{"role": "user", "content": query}]}
        )
        print(raw)
        # final_message = raw["messages"][-1].content
        # if isinstance(final_message, list):
        #     final_message = final_message[0]["text"]
        # final_message = final_message.replace("```json", "").replace("```", "").strip()
        # structured = parser.parse(final_message)
        # print(structured.type)
        final_output = extract_json(raw)
        print(final_output)
        # save_tool(final_output.model_dump_json(indent=2))
        try:
            save_tool(final_output)
        except:
            print("Failed to save")
        return final_output
    except Exception as e: 
        # print("Parsing failed:", e) 
        # print("Raw:", raw)
        return {
            "error": "Model request failed",
            "details": str(e)
        }



