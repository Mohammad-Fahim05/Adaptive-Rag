"""
ReAct agent setup for document retrieval and question answering.
"""

from langchain.agents import create_react_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate

from src.config.settings import Config
from src.llms.openai import llm

config = Config()

prompt = ChatPromptTemplate.from_messages([
    ("system", config.prompt("system_prompt")),
    ("human", "{input}\n\n{agent_scratchpad}"),
])


def get_agent_executor(retriever):
    """Bind the agent to the currently indexed document."""
    tools = [retriever]
    return AgentExecutor(
        agent=create_react_agent(llm, tools, prompt),
        tools=tools,
        handle_parsing_errors=True,
        max_iterations=3,
        return_intermediate_steps=True,
    )
