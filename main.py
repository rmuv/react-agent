from typing import List

from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langgraph.prebuilt import create_react_agent
from langsmith import traceable


class Source(BaseModel):
    """
    Represents a source used by the agent to provide information.

    Attributes:
        url (str): The URL of the source.
    """

    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """
    Schema for the agent's response, including the answer and the sources used.

    Attributes:
        answer (str): The agent's answer to the query.
        sources (List[Source]): List of sources used to generate the answer.
    """

    answer: str = Field(description="The agent's answer to the query")
    sources: List[Source] = Field(
        default_factory=list, description="List of sources used to generate the answer"
    )


llm = ChatOpenAI(model="gpt-5")
tools = [TavilySearch()]
agent = create_react_agent(model=llm, tools=tools, response_format=AgentResponse)


@traceable
def main():
    print("Hello from langchain-course!")
    result = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Whats the current weather in New York and provide sources for the information?"
                )
            ]
        }
    )
    print(result)


if __name__ == "__main__":
    main()
