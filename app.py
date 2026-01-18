"""
Backend-First GenSpark Agent Demo
Stateful autonomous agent with self-correcting loop and real web search.
"""

import os
import json
from typing import TypedDict, Literal, Optional
import streamlit as st
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from duckduckgo_search import DDGS

# ============================================================================
# Pydantic Models for Structured Outputs
# ============================================================================

class PlannerOutput(BaseModel):
    research_strategy: list[str] = Field(description="Specific queries to search for")
    narrative_arc: list[str] = Field(description="Story beats: Context, Problem, Solution, Proof, Ask")
    planned_slides: int = Field(ge=4, le=10)
    reasoning: str = Field(description="Chain-of-thought explanation")


class ResearchResult(BaseModel):
    query: str
    findings: list[str]
    source_url: Optional[str] = None


class Slide(BaseModel):
    title: str
    layout: Literal["HERO", "BULLET", "DATA", "TIMELINE", "COMPARISON"]
    content: list[str] = Field(description="2-4 bullet points")
    citation: Optional[str] = None


class ArchitectOutput(BaseModel):
    slides: list[Slide]
    reasoning: str


class ReviewerOutput(BaseModel):
    score: int = Field(ge=1, le=10)
    issues: list[str]
    needs_more_research: bool
    research_gaps: list[str] = Field(description="What to search for if needs_more_research")
    reasoning: str


# ============================================================================
# State Schema
# ============================================================================

class AgentState(TypedDict):
    input_doc: str
    plan: Optional[dict]
    research_results: list[dict]
    slides: list[dict]
    review: Optional[dict]
    iteration: int
    approved: bool


# ============================================================================
# DuckDuckGo Search
# ============================================================================

def search_web(query: str, max_results: int = 3) -> list[dict]:
    """Execute real web search via DuckDuckGo."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        return results
    except Exception as e:
        return [{"title": "Search failed", "body": str(e), "href": None}]


# ============================================================================
# Agent Functions
# ============================================================================

def get_llm():
    return ChatOpenAI(model="gpt-4o", temperature=0.7)


def planner_node(state: AgentState) -> dict:
    """Chain-of-thought analysis to plan research and narrative."""
    llm = get_llm().with_structured_output(PlannerOutput)

    prompt = f"""Analyze this document and create a presentation plan.

DOCUMENT:
{state['input_doc']}

Think step-by-step:
1. What key claims need external data to strengthen?
2. What is the narrative arc that will engage the audience?
3. How many slides are needed?

Output:
- research_strategy: specific search queries to find supporting data (e.g., "Globex Corp revenue 2024", "APAC enterprise software market size")
- narrative_arc: ordered story beats (e.g., ["Context", "Problem", "Solution", "Proof", "Ask"])
- planned_slides: number of slides (4-10)
- reasoning: your chain-of-thought analysis"""

    result = llm.invoke(prompt)
    return {"plan": result.model_dump()}


def researcher_node(state: AgentState) -> dict:
    """Execute DuckDuckGo searches based on plan or review gaps."""
    llm = get_llm()

    # Determine what to search for
    if state.get("review") and state["review"].get("research_gaps"):
        # Loop back - search for gaps identified by reviewer
        queries = state["review"]["research_gaps"]
    elif state.get("plan"):
        queries = state["plan"].get("research_strategy", [])
    else:
        queries = ["general information"]

    all_results = []
    for query in queries[:5]:  # Limit to 5 queries
        search_results = search_web(query)

        # Extract findings from search results
        findings = []
        source_url = None
        for r in search_results:
            if r.get("body"):
                findings.append(r["body"][:200])  # Truncate long snippets
            if not source_url and r.get("href"):
                source_url = r["href"]

        all_results.append({
            "query": query,
            "findings": findings,
            "source_url": source_url
        })

    # Merge with existing results
    existing = state.get("research_results", [])
    return {"research_results": existing + all_results}


def architect_node(state: AgentState) -> dict:
    """Build slides using research and plan."""
    llm = get_llm().with_structured_output(ArchitectOutput)

    plan = state.get("plan", {})
    research = state.get("research_results", [])

    # Format research for prompt
    research_text = ""
    for r in research:
        research_text += f"\nQuery: {r['query']}\n"
        for f in r.get("findings", []):
            research_text += f"  - {f}\n"
        if r.get("source_url"):
            research_text += f"  Source: {r['source_url']}\n"

    prompt = f"""Design a presentation based on this plan and research.

DOCUMENT:
{state['input_doc']}

PLAN:
- Narrative Arc: {' -> '.join(plan.get('narrative_arc', []))}
- Planned Slides: {plan.get('planned_slides', 5)}
- Reasoning: {plan.get('reasoning', 'N/A')}

RESEARCH FINDINGS:
{research_text}

Templates:
- HERO: Opening/closing impact slides
- BULLET: Standard bullet points
- DATA: Key metrics with numbers
- TIMELINE: Sequential events/phases
- COMPARISON: Before/after, pros/cons

For each slide:
- title: concise headline
- layout: HERO|BULLET|DATA|TIMELINE|COMPARISON
- content: 2-4 bullet points (for DATA use "Value: Label" format)
- citation: source URL if using researched data

Follow the narrative arc. Include citations where data came from research."""

    result = llm.invoke(prompt)
    return {"slides": [s.model_dump() for s in result.slides]}


def reviewer_node(state: AgentState) -> dict:
    """Evaluate slides and decide if more research needed."""
    llm = get_llm().with_structured_output(ReviewerOutput)

    slides = state.get("slides", [])
    slides_text = "\n".join([
        f"Slide {i+1} [{s['layout']}]: {s['title']}\n  " + "\n  ".join(s['content'])
        for i, s in enumerate(slides)
    ])

    prompt = f"""Review these slides for quality.

SLIDES:
{slides_text}

ORIGINAL DOCUMENT:
{state['input_doc']}

Evaluate:
1. Are claims supported by data/citations?
2. Is the narrative arc clear?
3. Any missing information that weakens the presentation?

If slides lack supporting data for key claims, set needs_more_research=true and specify what to search for in research_gaps.

Output:
- score: 1-10 quality rating
- issues: specific problems found
- needs_more_research: true if slides need more data
- research_gaps: specific queries to fill gaps (e.g., "Globex Corp market share")
- reasoning: your evaluation"""

    result = llm.invoke(prompt)
    return {
        "review": result.model_dump(),
        "iteration": state.get("iteration", 0) + 1
    }


# ============================================================================
# Conditional Routing
# ============================================================================

def route_after_review(state: AgentState) -> str:
    """Route back to researcher if more data needed, else end."""
    review = state.get("review", {})
    iteration = state.get("iteration", 0)

    if review.get("needs_more_research") and iteration < 3:
        return "researcher"
    return END


# ============================================================================
# Build Graph
# ============================================================================

def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("architect", architect_node)
    graph.add_node("reviewer", reviewer_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "architect")
    graph.add_edge("architect", "reviewer")
    graph.add_conditional_edges("reviewer", route_after_review, {
        "researcher": "researcher",
        END: END
    })

    return graph.compile()


# ============================================================================
# Streamlit Debug Console UI
# ============================================================================

SAMPLE_DOC = """# Project Falcon - Q3 Strategy

## Executive Summary
Globex Corp is expanding into the APAC market with a phased approach targeting enterprise clients.

## Timeline
- Q3 2024: Market research and partner identification
- Q4 2024: Pilot program with 3 key accounts
- Q1 2025: Full regional launch

## Key Metrics
- Target market share: 15% within 18 months
- Initial investment: $2.4M
- Projected ROI: 340% by Q4 2025

## Risks & Mitigations
- Regulatory complexity -> Local legal partnerships
- Currency volatility -> Hedging strategy in place
"""


def main():
    st.set_page_config(page_title="GenSpark Agent Demo", layout="wide")

    st.title("GenSpark Agent Demo")
    st.caption("Autonomous agent with self-correcting loop + real web search")

    # Session state init
    if "state" not in st.session_state:
        st.session_state.state = None
    if "phase" not in st.session_state:
        st.session_state.phase = "input"
    if "history" not in st.session_state:
        st.session_state.history = []  # Track state changes

    # Check API key
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        api_key = st.text_input("OpenAI API Key", type="password")
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Input")
        doc_input = st.text_area("Document:", value=SAMPLE_DOC, height=300)

        if st.button("Run Agent", type="primary"):
            st.session_state.phase = "planning"
            st.session_state.state = {
                "input_doc": doc_input,
                "plan": None,
                "research_results": [],
                "slides": [],
                "review": None,
                "iteration": 0,
                "approved": False
            }
            st.session_state.history = []
            st.rerun()

    with col2:
        st.subheader("Agent State")

        # PHASE: PLANNING
        if st.session_state.phase == "planning":
            with st.spinner("Planner analyzing..."):
                result = planner_node(st.session_state.state)
                st.session_state.state.update(result)
                st.session_state.history.append({"node": "planner", "output": result})

            st.success("Plan ready")
            with st.expander("Planner Output", expanded=True):
                st.json(st.session_state.state.get("plan", {}))

            if st.button("Approve Plan", type="primary"):
                st.session_state.state["approved"] = True
                st.session_state.phase = "running"
                st.rerun()

        # PHASE: RUNNING (autonomous)
        elif st.session_state.phase == "running":
            state = st.session_state.state

            # Run researcher -> architect -> reviewer loop
            iteration_count = 0
            max_iterations = 3

            while iteration_count < max_iterations:
                iteration_count += 1

                # Researcher
                with st.spinner(f"Iteration {iteration_count}: Researcher searching..."):
                    result = researcher_node(state)
                    state.update(result)
                    st.session_state.history.append({"node": "researcher", "output": result, "iteration": iteration_count})

                with st.expander(f"Researcher Output (iter {iteration_count})", expanded=False):
                    st.json(result)

                # Architect
                with st.spinner(f"Iteration {iteration_count}: Architect building slides..."):
                    result = architect_node(state)
                    state.update(result)
                    st.session_state.history.append({"node": "architect", "output": result, "iteration": iteration_count})

                with st.expander(f"Architect Output (iter {iteration_count})", expanded=False):
                    st.json(result)

                # Reviewer
                with st.spinner(f"Iteration {iteration_count}: Reviewer evaluating..."):
                    result = reviewer_node(state)
                    state.update(result)
                    st.session_state.history.append({"node": "reviewer", "output": result, "iteration": iteration_count})

                with st.expander(f"Reviewer Output (iter {iteration_count})", expanded=True):
                    st.json(result)

                # Check if loop back
                review = state.get("review", {})
                if not review.get("needs_more_research"):
                    st.success(f"Reviewer satisfied. Score: {review.get('score', 'N/A')}/10")
                    break
                else:
                    st.warning(f"Reviewer needs more research: {review.get('research_gaps', [])}")

            st.session_state.state = state
            st.session_state.phase = "complete"
            st.rerun()

        # PHASE: COMPLETE
        elif st.session_state.phase == "complete":
            state = st.session_state.state

            # Show iteration count
            st.metric("Total Iterations", state.get("iteration", 0))

            # State expanders
            with st.expander("Plan", expanded=False):
                st.json(state.get("plan", {}))

            with st.expander("Research Results", expanded=False):
                st.json(state.get("research_results", []))

            with st.expander("Final Review", expanded=False):
                st.json(state.get("review", {}))

            # Slides output
            st.subheader("Generated Slides")
            for i, slide in enumerate(state.get("slides", [])):
                with st.expander(f"Slide {i+1}: {slide.get('title', 'Untitled')}", expanded=True):
                    st.write(f"**Layout:** {slide.get('layout', 'N/A')}")
                    for bullet in slide.get("content", []):
                        st.write(f"- {bullet}")
                    if slide.get("citation"):
                        st.caption(f"Source: {slide['citation']}")

            # Full state history
            with st.expander("Full State History", expanded=False):
                for entry in st.session_state.history:
                    st.write(f"**{entry['node']}** (iter {entry.get('iteration', 1)})")
                    st.json(entry["output"])
                    st.divider()

            if st.button("Reset"):
                st.session_state.phase = "input"
                st.session_state.state = None
                st.session_state.history = []
                st.rerun()


if __name__ == "__main__":
    main()
