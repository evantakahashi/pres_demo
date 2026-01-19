"""Pydantic models and state schema for presentation agent."""

from typing import TypedDict, Literal, Optional
from pydantic import BaseModel, Field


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
    needs_visual: bool = Field(default=False, description="Whether slide would benefit from generated visual")
    visual_prompt: Optional[str] = Field(default=None, description="Diagram description for HTML generation")
    image_url: Optional[str] = Field(default=None, description="Generated image URL (deprecated)")
    slide_html: Optional[str] = Field(default=None, description="Complete Tailwind HTML for iframe rendering")


class ArchitectOutput(BaseModel):
    slides: list[Slide]
    reasoning: str


class ReviewerOutput(BaseModel):
    score: int = Field(ge=1, le=10)
    issues: list[str]
    needs_more_research: bool
    research_gaps: list[str] = Field(description="What to search for if needs_more_research")
    reasoning: str


class AgentState(TypedDict):
    input_doc: str
    plan: Optional[dict]
    research_results: list[dict]
    slides: list[dict]
    review: Optional[dict]
    iteration: int
    approved: bool
