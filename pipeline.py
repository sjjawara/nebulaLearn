import os
import json
from typing import TypedDict
from langgraph.graph import StateGraph, END
from agent1 import ingest_youtube
from agent2 import classify_bloom
from agent3 import generate_study_environment

# Define the state that flows between agents
class LectureState(TypedDict):
    url: str
    lecture_json: str
    bloom_json: str
    study_environment: str
    error: str

# Agent node functions
def agent1_node(state: LectureState) -> LectureState:
    print("Agent 1: Ingesting transcript...")
    result = ingest_youtube(state["url"])
    if "Error" in result:
        return {**state, "error": result}
    return {**state, "lecture_json": result}

def agent2_node(state: LectureState) -> LectureState:
    print("Agent 2: Classifying with Bloom's Taxonomy...")
    result = classify_bloom(state["lecture_json"])
    return {**state, "bloom_json": result}

def agent3_node(state: LectureState) -> LectureState:
    print("Agent 3: Generating study environment...")
    result = generate_study_environment(state["bloom_json"])
    return {**state, "study_environment": result}

def error_check(state: LectureState) -> str:
    if state.get("error"):
        return "end"
    return "agent2"

# Build the graph
def build_pipeline():
    graph = StateGraph(LectureState)

    # Add nodes
    graph.add_node("agent1", agent1_node)
    graph.add_node("agent2", agent2_node)
    graph.add_node("agent3", agent3_node)

    # Set entry point
    graph.set_entry_point("agent1")

    # Add edges with error checking after agent1
    graph.add_conditional_edges("agent1", error_check, {
        "agent2": "agent2",
        "end": END
    })
    graph.add_edge("agent2", "agent3")
    graph.add_edge("agent3", END)

    return graph.compile()

# Run the pipeline
if __name__ == "__main__":
    pipeline = build_pipeline()

    initial_state = {
        "url": "https://www.youtube.com/watch?v=J7DzL2_Na80",
        "lecture_json": "",
        "bloom_json": "",
        "study_environment": "",
        "error": ""
    }

    result = pipeline.invoke(initial_state)

    if result["error"]:
        print(f"Pipeline failed: {result['error']}")
    else:
        print("Pipeline complete. Study environment:")
        print(result["study_environment"])