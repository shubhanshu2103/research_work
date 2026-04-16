import crewai
import autogen_agentchat
import langgraph
import importlib.metadata

print("CrewAI version:", crewai.__version__)
print("AutoGen version:", autogen_agentchat.__version__)
print("LangGraph version:", importlib.metadata.version("langgraph"))