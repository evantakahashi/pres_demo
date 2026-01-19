"""FastAPI backend for presentation agent."""

from dotenv import load_dotenv
load_dotenv()

import os
import uuid
import asyncio
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, BackgroundTasks
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from agents import run_agent_stream

# In-memory job storage
jobs: dict[str, dict] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    jobs.clear()


app = FastAPI(lifespan=lifespan)

# Mount static files and templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


SAMPLE_DOC = """# 2024 Annual Technology Review: AI Integration Strategy

## Executive Summary
Our organization has made significant strides in AI adoption across multiple business units. This report summarizes key achievements, challenges, and the roadmap for 2025.

## Key Achievements
- Deployed GPT-4 powered customer service chatbot reducing ticket volume by 42%
- Implemented predictive maintenance ML models saving $2.3M annually
- Launched internal code assistant improving developer productivity by 28%
- Established AI Ethics Committee with cross-functional representation

## Financial Impact
- Total AI investment: $8.5M
- Cost savings realized: $4.2M
- Revenue attribution: $12.1M from AI-enhanced products
- ROI: 192% on AI initiatives

## Technical Infrastructure
- Migrated 85% of ML workloads to cloud-native Kubernetes clusters
- Established MLOps pipeline with automated model retraining
- Reduced model deployment time from 2 weeks to 4 hours
- Implemented comprehensive model monitoring and drift detection

## Challenges Encountered
- Data quality issues in legacy systems delayed 3 projects
- Talent acquisition remains competitive - 4 senior roles unfilled
- Regulatory uncertainty around EU AI Act compliance
- Integration friction with legacy ERP systems

## 2025 Roadmap
- Q1: Launch AI-powered demand forecasting for supply chain
- Q2: Deploy multimodal document processing system
- Q3: Scale customer service AI to all product lines
- Q4: Implement real-time fraud detection system

## Resource Requirements
- Headcount: 12 additional ML engineers, 3 AI ethicists
- Infrastructure: $3.2M cloud compute expansion
- Training: $500K for upskilling existing workforce
- External partners: 2 strategic AI vendor relationships

## Risk Assessment
- High: Regulatory compliance costs may exceed budget
- Medium: Key personnel retention during market competition
- Low: Technical debt from rapid prototyping phase

## Recommendations
1. Accelerate EU AI Act compliance audit
2. Establish AI Center of Excellence
3. Increase investment in synthetic data generation
4. Formalize vendor evaluation framework
"""


class GenerateRequest(BaseModel):
    document: str


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {
        "request": request,
        "sample_doc": SAMPLE_DOC
    })


@app.post("/api/generate")
async def generate(req: GenerateRequest, background_tasks: BackgroundTasks):
    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        "status": "pending",
        "progress": [],
        "slides": [],
        "error": None
    }

    background_tasks.add_task(run_generation, job_id, req.document)
    return {"job_id": job_id}


def run_generation(job_id: str, document: str):
    """Run agent pipeline in background."""
    try:
        jobs[job_id]["status"] = "running"

        for update in run_agent_stream(document):
            node_name = update["node"]
            output = update["output"]

            jobs[job_id]["progress"].append({
                "node": node_name,
                "data": output
            })

            # Extract slides after visualizer (includes images) or architect
            if node_name == "visualizer" and "slides" in output:
                jobs[job_id]["slides"] = output["slides"]
            elif node_name == "architect" and "slides" in output and not jobs[job_id]["slides"]:
                jobs[job_id]["slides"] = output["slides"]

        jobs[job_id]["status"] = "complete"

    except Exception as e:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"] = str(e)


@app.get("/api/status/{job_id}")
async def status_stream(job_id: str):
    """SSE stream for agent progress."""
    async def event_generator():
        if job_id not in jobs:
            yield f"data: {{'error': 'Job not found'}}\n\n"
            return

        last_progress_len = 0

        while True:
            job = jobs.get(job_id)
            if not job:
                break

            # Send new progress updates
            current_len = len(job["progress"])
            if current_len > last_progress_len:
                for i in range(last_progress_len, current_len):
                    progress = job["progress"][i]
                    import json
                    yield f"data: {json.dumps({'type': 'progress', 'node': progress['node'], 'data': progress['data']})}\n\n"
                last_progress_len = current_len

            # Check if done
            if job["status"] == "complete":
                import json
                yield f"data: {json.dumps({'type': 'complete', 'job_id': job_id})}\n\n"
                break
            elif job["status"] == "error":
                import json
                yield f"data: {json.dumps({'type': 'error', 'message': job['error']})}\n\n"
                break

            await asyncio.sleep(0.5)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )


@app.get("/api/slides/{job_id}")
async def get_slides(job_id: str):
    """Return slides for a completed job."""
    if job_id not in jobs:
        return {"error": "Job not found"}

    job = jobs[job_id]
    return {
        "status": job["status"],
        "slides": job["slides"],
        "progress": job["progress"]
    }


@app.get("/api/slides-html/{job_id}", response_class=HTMLResponse)
async def slides_html(request: Request, job_id: str):
    """Return rendered slide HTML fragment for inline display."""
    if job_id not in jobs:
        return HTMLResponse("<p>Job not found</p>", status_code=404)

    job = jobs[job_id]
    return templates.TemplateResponse("_slides_partial.html", {
        "request": request,
        "slides": job["slides"],
        "job_id": job_id
    })


@app.get("/api/slide-html/{job_id}/{slide_index}", response_class=HTMLResponse)
async def get_slide_html(job_id: str, slide_index: int):
    """Return raw HTML for a single slide (iframe src)."""
    if job_id not in jobs:
        return HTMLResponse("<p>Job not found</p>", status_code=404)

    job = jobs[job_id]
    slides = job.get("slides", [])

    if slide_index < 0 or slide_index >= len(slides):
        return HTMLResponse("<p>Slide not found</p>", status_code=404)

    slide = slides[slide_index]
    slide_html = slide.get("slide_html")

    if not slide_html:
        return HTMLResponse("<p>No HTML for this slide</p>", status_code=404)

    return HTMLResponse(slide_html)


@app.get("/slides/{job_id}", response_class=HTMLResponse)
async def slides_page(request: Request, job_id: str):
    """Render slides page."""
    if job_id not in jobs:
        return templates.TemplateResponse("index.html", {
            "request": request,
            "sample_doc": SAMPLE_DOC,
            "error": "Job not found"
        })

    job = jobs[job_id]
    return templates.TemplateResponse("slides.html", {
        "request": request,
        "job_id": job_id,
        "slides": job["slides"],
        "progress": job["progress"]
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
