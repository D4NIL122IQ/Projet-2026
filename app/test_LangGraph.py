from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

# 👇 On importe le connecteur Ollama
from langchain_ollama import ChatOllama


# -----------------------------
# 1️⃣ Etat global
# -----------------------------
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# -----------------------------
# 2️⃣ Initialisation du LLM (Le changement est ici)
# -----------------------------
# On indique le nom EXACT du modèle que tu as téléchargé.
# Si tu as un doute sur le nom, tape "ollama list" dans ton terminal.
llm = ChatOllama(model="gemma3:1b", temperature=0)


# -----------------------------
# 3️⃣ Nœud agent
# -----------------------------
def agent_node(state: AgentState):
    print(f"🤖 Interrogation de {llm.model} en local...")

    # L'appel se fait ici. Ollama va charger Gemma en mémoire.
    response = llm.invoke(state["messages"])

    return {"messages": [response]}


# -----------------------------
# 4️⃣ Construction du graphe
# -----------------------------
builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)
builder.add_edge(START, "agent")
builder.add_edge("agent", END)
graph = builder.compile()

# -----------------------------
# 5️⃣ Lancement
# -----------------------------
if __name__ == "__main__":
    try:
        # Test avec une question simple
        result = graph.invoke({
            "messages": [HumanMessage(content="Bonjour ! En une phrase, calcule 1+(1+2)*2?")]
        })

        print("\n--- Réponse de Gemma ---")
        print(result["messages"][-1].content)

    except Exception as e:
        print(f"❌ Erreur : {e}")
        print("Vérifie que l'application Ollama tourne bien en arrière-plan.")