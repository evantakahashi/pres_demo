# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run the app (requires OPENAI_API_KEY env var)
export OPENAI_API_KEY=sk-...
streamlit run app.py
```

## Architecture

Single-file Streamlit app (`app.py`) using LangGraph for multi-agent presentation generation.

### Agent Pipeline
```
START → Director → Researcher → Architect → QA → END
```

| Agent | Purpose |
|-------|---------|
| Director | Classify doc type, extract themes, set presentation mode |
| Researcher | Identify entities, data points, suggest visuals |
| Architect | Design 4-7 slides with semantic templates |
| QA | Review clarity/balance/flow, polish final output |

### Key Patterns
- **Structured outputs**: Pydantic models (`DirectorOutput`, `ResearcherOutput`, etc.) with `ChatOpenAI.with_structured_output()`
- **State management**: `PresentationState` TypedDict flows through graph
- **Streaming**: `graph.stream(state, stream_mode="updates")` for live agent logs
- **Templates**: `HERO`, `TEXT_BLOCK`, `DATA_GRID`, `TIMELINE`, `BULLET_LIST`, `COMPARISON`
