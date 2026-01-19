"""LangGraph agent pipeline for presentation generation."""

from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from duckduckgo_search import DDGS
from openai import OpenAI

from models import (
    AgentState,
    PlannerOutput,
    ArchitectOutput,
    ReviewerOutput,
)


def search_web(query: str, max_results: int = 3) -> list[dict]:
    """Execute real web search via DuckDuckGo."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        return results
    except Exception as e:
        return [{"title": "Search failed", "body": str(e), "href": None}]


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
    # Determine what to search for
    if state.get("review") and state["review"].get("research_gaps"):
        queries = state["review"]["research_gaps"]
    elif state.get("plan"):
        queries = state["plan"].get("research_strategy", [])
    else:
        queries = ["general information"]

    all_results = []
    for query in queries[:5]:
        search_results = search_web(query)

        findings = []
        source_url = None
        for r in search_results:
            if r.get("body"):
                findings.append(r["body"][:200])
            if not source_url and r.get("href"):
                source_url = r["href"]

        all_results.append({
            "query": query,
            "findings": findings,
            "source_url": source_url
        })

    existing = state.get("research_results", [])
    return {"research_results": existing + all_results}


def architect_node(state: AgentState) -> dict:
    """Build slides using research and plan."""
    llm = get_llm().with_structured_output(ArchitectOutput)

    plan = state.get("plan", {})
    research = state.get("research_results", [])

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
- needs_visual: true if slide would benefit from a generated image
- visual_prompt: if needs_visual, a detailed DALL-E prompt for the image (professional, business-style)

Visual guidelines:
- needs_visual: true for slides needing DIAGRAMS (flowcharts, architecture, timelines, processes)
- visual_prompt: Describe the diagram structure, NOT a photo
  Examples:
  - "Flowchart: Input -> Process -> Output with icons"
  - "Architecture diagram: 3-tier system with database, API, frontend"
  - "Timeline: 4 phases from Q1 to Q4 with milestones"
  - "Comparison: Side-by-side boxes for Before vs After"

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


HTML_SLIDE_SYSTEM_PROMPT = """You generate self-contained HTML slides for presentations.
Requirements:
- Include Tailwind CDN: <script src="https://cdn.tailwindcss.com"></script>
- Include FontAwesome: <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
- Fixed dimensions: width 1280px, height 720px, no scrolling
- Dark theme: slate-900 background, white/gray text
- Build diagrams from divs, CSS, and icons - NO external images
- Use flexbox/grid for layouts
- Icons for visual interest (FontAwesome)
- OUTPUT ONLY the complete HTML document, no markdown code blocks"""


def generate_slide_html(slide: dict) -> str:
    """Generate complete HTML slide using GPT-4."""
    try:
        client = OpenAI()

        user_prompt = f"""Create an HTML slide for a presentation.

Slide data:
- Title: {slide.get('title', '')}
- Layout: {slide.get('layout', '')}
- Content: {slide.get('content', [])}
- Visual description: {slide.get('visual_prompt', '')}

The visual_prompt describes what diagram/visualization to create using HTML/CSS/icons.
Make it visually impressive with gradients, icons, and clean typography."""

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": HTML_SLIDE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.7
        )

        html = response.choices[0].message.content
        # Strip markdown code blocks if present
        if html.startswith("```html"):
            html = html[7:]
        if html.startswith("```"):
            html = html[3:]
        if html.endswith("```"):
            html = html[:-3]
        return html.strip()
    except Exception as e:
        print(f"HTML generation error: {e}")
        return None


def visualizer_node(state: AgentState) -> dict:
    """Generate HTML for ALL slides."""
    slides = state.get("slides", [])
    updated_slides = []
    generated_count = 0

    for slide in slides:
        slide_html = generate_slide_html(slide)
        if slide_html:
            slide["slide_html"] = slide_html
            generated_count += 1
        updated_slides.append(slide)

    return {"slides": updated_slides, "html_generated": generated_count}


def route_after_review(state: AgentState) -> str:
    """Route back to researcher if more data needed, else end."""
    review = state.get("review", {})
    iteration = state.get("iteration", 0)

    if review.get("needs_more_research") and iteration < 3:
        return "researcher"
    return END


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("architect", architect_node)
    graph.add_node("visualizer", visualizer_node)
    graph.add_node("reviewer", reviewer_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "architect")
    graph.add_edge("architect", "visualizer")
    graph.add_edge("visualizer", "reviewer")
    graph.add_conditional_edges("reviewer", route_after_review, {
        "researcher": "researcher",
        END: END
    })

    return graph.compile()


# Generator for streaming updates
def run_agent_stream(input_doc: str):
    """Run agent and yield updates for each step."""
    graph = build_graph()

    state = {
        "input_doc": input_doc,
        "plan": None,
        "research_results": [],
        "slides": [],
        "review": None,
        "iteration": 0,
        "approved": False
    }

    for update in graph.stream(state, stream_mode="updates"):
        for node_name, node_output in update.items():
            yield {"node": node_name, "output": node_output}
