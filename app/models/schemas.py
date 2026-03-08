from __future__ import annotations

from pydantic import BaseModel, Field


class Region(BaseModel):
    region_id: str = Field(description="Unique identifier for this region")
    type: str = Field(description="Region type: text, table, figure, title, header, footer, chart, formula, etc.")
    bbox: list[float] = Field(description="Bounding box [x1, y1, x2, y2] in pixel coordinates")
    confidence: float = Field(description="Detection confidence score")
    content: str | None = Field(default=None, description="Extracted content (markdown text, table HTML, LaTeX, etc.)")
    page_number: int = Field(description="Page number this region belongs to")
    image_base64: str | None = Field(
        default=None,
        description="Base64-encoded cropped image of this region (for figures, charts, tables)",
    )


class PageResult(BaseModel):
    page_number: int
    markdown_text: str = Field(description="Markdown text for this page")
    regions: list[Region] = Field(default_factory=list, description="Detected layout regions with bounding boxes")


class OCRResponse(BaseModel):
    success: bool = True
    markdown: str = Field(description="Full document markdown (all pages concatenated)")
    pages: list[PageResult] = Field(description="Per-page results with layout regions")
    total_pages: int
    metadata: dict = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str = "ok"
    device: str
    models: dict = Field(default_factory=dict)
    pipeline_ready: bool
