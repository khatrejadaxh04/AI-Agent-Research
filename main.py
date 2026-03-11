from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from tools import search_tool, wiki_tool, save_tool
import json

load_dotenv()

class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]


llm = ChatGroq(
    model="qwen/qwen3-32b",
    temperature=1
)

parser = PydanticOutputParser(pydantic_object=ResearchResponse)

agent = create_agent(
    model=llm,
    tools=[search_tool, wiki_tool, save_tool],
    system_prompt="""
You are a research assistant.
Use the available tools when needed.
When done researching, you MUST call save_tool with a JSON string in this exact format:

{
  "topic": "",
  "summary": "",
  "sources": [],
  "tools_used": []
}
"""
)

def extract_final_content(response):
    """Try multiple strategies to extract the research result."""
    
    # Strategy 1: Look for save_tool call args
    for msg in response["messages"]:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for call in msg.tool_calls:
                if call["name"] == "save_tool":
                    data = call["args"].get("data") or call["args"].get("input") or call["args"]
                    if isinstance(data, str):
                        return json.loads(data)
                    elif isinstance(data, dict):
                        return data

    # Strategy 2: Parse the last AI message content as JSON
    for msg in reversed(response["messages"]):
        content = getattr(msg, "content", "")
        if isinstance(content, str) and "{" in content:
            try:
                cleaned = content.replace("```json", "").replace("```", "").strip()
                # Find the JSON object
                start = cleaned.find("{")
                end = cleaned.rfind("}") + 1
                if start != -1 and end > start:
                    return json.loads(cleaned[start:end])
            except json.JSONDecodeError:
                continue

    return None

def run_research(query: str):
    raw = None
    try:
        raw = agent.invoke(
            {"messages": [{"role": "user", "content": query}]}
        )

        final_output = extract_final_content(raw)
        
        if final_output is None:
            print("Could not extract structured output")
            return None

        print("Extracted output:", final_output)

        # Save using save_tool — pass as JSON string
        try:
            save_tool.invoke(json.dumps(final_output, indent=2))
            print("Saved successfully")
        except Exception as e:
            print(f"Failed to save: {e}")

        return final_output

    except Exception as e:
        print("Agent failed:", e)
        return {"error": "Model request failed", "details": str(e)}


run_research("What is life")