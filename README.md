# PaddleOCR Medical Document API

GPU-accelerated API server using PaddleOCR's **PP-StructureV3** pipeline to convert medical book pages/PDFs into structured output with text, tables, images, and layout regions.

## Features

- Full document parsing: text, tables, figures, charts, formulas, headers, footers
- Markdown output with embedded images
- JSON with bounding boxes and base64 crops for every detected region
- PDF and image input support
- Batch processing endpoint

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/v1/ocr/process` | Process a single PDF or image |
| `POST` | `/api/v1/ocr/process-batch` | Process multiple files |
| `GET` | `/api/v1/health` | Health check and pipeline status |
| `GET` | `/docs` | Interactive API documentation (Swagger) |

## Quick Start

### Option 1: Docker (Recommended)

```bash
cp .env.example .env
# Edit .env as needed
docker compose up --build
```

### Option 2: Manual Setup

```bash
# 1. Install PaddlePaddle GPU (CUDA 11.8)
pip install paddlepaddle-gpu==3.3.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu118/

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy and edit env
cp .env.example .env

# 4. Run
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Option 3: CUDA 12.6

```bash
pip install paddlepaddle-gpu==3.3.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
pip install -r requirements.txt
```

## Client Usage Guide

### curl

```bash
# Process a single image
curl -X POST -F "file=@page.png" http://localhost:8000/api/v1/ocr/process

# Process a PDF
curl -X POST -F "file=@medical_book.pdf" http://localhost:8000/api/v1/ocr/process

# Batch processing
curl -X POST -F "files=@page1.png" -F "files=@page2.png" http://localhost:8000/api/v1/ocr/process-batch

# Health check
curl http://localhost:8000/api/v1/health
```

### Python

```python
import requests

BASE_URL = "http://localhost:8000/api/v1"

# Health check
r = requests.get(f"{BASE_URL}/health")
print(r.json())  # {"status": "ok", "pipeline_ready": true, ...}

# Process a single file
with open("medical_page.pdf", "rb") as f:
    r = requests.post(f"{BASE_URL}/ocr/process", files={"file": f})
result = r.json()

# Get the full markdown
print(result["markdown"])

# Iterate over detected regions
for page in result["pages"]:
    for region in page["regions"]:
        print(f"[{region['type']}] at {region['bbox']}")

        # Tables have HTML content
        if region["type"] == "table":
            print(f"  HTML: {region['content']}")

        # Visual regions (tables, figures, charts) have a base64 crop
        # you can forward to a vision LLM or another recognizer
        if region["image_base64"]:
            print(f"  Has image crop ({len(region['image_base64'])} chars)")

# Batch processing
files = [
    ("files", open("page1.png", "rb")),
    ("files", open("page2.png", "rb")),
]
r = requests.post(f"{BASE_URL}/ocr/process-batch", files=files)
results = r.json()  # list of OCRResponse objects
```

### JavaScript / TypeScript

```typescript
// Process a file
const form = new FormData();
form.append("file", fileInput.files[0]);

const res = await fetch("http://localhost:8000/api/v1/ocr/process", {
  method: "POST",
  body: form,
});
const result = await res.json();

// Get all tables from the response
const tables = result.pages.flatMap((page) =>
  page.regions.filter((r) => r.type === "table")
);

// Get all visual regions (figures, charts) with their crops
const visuals = result.pages.flatMap((page) =>
  page.regions.filter((r) => r.image_base64)
);

// Forward a figure crop to a vision LLM
for (const region of visuals) {
  const imageData = region.image_base64; // base64-encoded PNG
  // Send to your vision model API...
}
```

### Forwarding regions to another service

Every detected visual region includes an `image_base64` crop and `bbox` coordinates. Use these to send regions to specialized recognizers:

```python
import requests
import base64

result = requests.post(
    "http://localhost:8000/api/v1/ocr/process",
    files={"file": open("scan.pdf", "rb")},
).json()

for page in result["pages"]:
    for region in page["regions"]:
        if region["type"] in ("figure", "chart", "table") and region["image_base64"]:
            # Decode the crop
            image_bytes = base64.b64decode(region["image_base64"])

            # Forward to a vision LLM, another OCR service, etc.
            resp = requests.post(
                "https://your-other-service/api/analyze",
                files={"image": ("crop.png", image_bytes, "image/png")},
                data={
                    "region_type": region["type"],
                    "bbox": str(region["bbox"]),
                    "page": region["page_number"],
                    "ocr_content": region["content"] or "",
                },
            )
```

## Response Format

```json
{
  "success": true,
  "markdown": "Patient Medical Report\n\nName: John Doe...\n\n<table>...</table>\n\nLab Results...",
  "pages": [
    {
      "page_number": 1,
      "markdown_text": "...",
      "regions": [
        {
          "region_id": "p1_b0_a1b2c3d4",
          "type": "text",
          "bbox": [24.0, 17.0, 142.0, 31.0],
          "confidence": 1.0,
          "content": "Patient Medical Report",
          "page_number": 1,
          "image_base64": null
        },
        {
          "region_id": "p1_b4_e5f6g7h8",
          "type": "table",
          "bbox": [15.0, 204.0, 784.0, 337.0],
          "confidence": 1.0,
          "content": "<html><body><table><tr><td>Medication</td><td>Dosage</td>...</table></body></html>",
          "page_number": 1,
          "image_base64": "iVBORw0KGgo..."
        },
        {
          "region_id": "p1_b5_c9d0e1f2",
          "type": "figure",
          "bbox": [50.0, 500.0, 550.0, 800.0],
          "confidence": 1.0,
          "content": null,
          "page_number": 1,
          "image_base64": "iVBORw0KGgo..."
        }
      ]
    }
  ],
  "total_pages": 1,
  "metadata": {
    "file_name": "scan.pdf",
    "images": {}
  }
}
```

### Region types

| Type | `content` | `image_base64` | Description |
|------|-----------|----------------|-------------|
| `text` | Extracted text | `null` | Plain text paragraph |
| `title` | Extracted text | `null` | Section heading |
| `header` / `footer` | Extracted text | `null` | Page header/footer |
| `table` | HTML table markup | Cropped image | Structured table |
| `figure` | `null` | Cropped image | Image/diagram |
| `chart` | Table from chart data | Cropped image | Bar/line/pie chart |
| `formula` | LaTeX string | Cropped image | Mathematical equation |

Text regions get `content` only. Visual regions get both `content` (when parseable) and `image_base64` (always).

## Architecture: How PP-StructureV3 Uses the GPU

Understanding this is critical before choosing your machine.

### It's NOT one model — it's a pipeline of ~6 models

PP-StructureV3 is a **sequential pipeline** of multiple models that run one after another on each page:

1. **Layout Detection** (PP-DocLayout-L) — finds regions: text, tables, figures, charts, formulas, headers, etc.
2. **Text Detection** (PP-OCRv5_server_det) — locates text lines within text regions
3. **Text Recognition** (PP-OCRv5_server_rec) — reads the text
4. **Table Structure Recognition** (SLANeXt) — parses table cells and structure
5. **Formula Recognition** (PP-FormulaNet-L) — converts equations to LaTeX
6. **Chart Recognition** (PP-Chart2Table) — converts charts to tables

Each page goes through all relevant models sequentially. There is **no native batch processing across pages** — the pipeline processes one page at a time through this chain.

### VRAM usage: it's about model loading, not page count

All models are loaded into VRAM at startup and stay resident. Processing more pages does NOT significantly increase VRAM — the models are already loaded. What changes is the **intermediate tensor memory**, which is relatively small per page.

| Configuration | Avg VRAM | Peak VRAM | Speed (A100) |
|---------------|----------|-----------|--------------|
| **Default (server models)** | 21.1 GB | 21.8 GB | ~1.12 sec/page |
| **With chart recognition** | 36.7 GB | 37.4 GB | ~1.38 sec/page |
| **Lightweight (mobile models)** | 7.1 GB | 7.5 GB | ~0.61 sec/page |

**Key insight**: 1 page vs 100 pages uses roughly the same VRAM. The difference is just wall-clock time (100 pages = ~112 seconds on A100 with default models).

### Parallelism: model replicas, not batching

PP-StructureV3 does **not** batch multiple pages through one model instance simultaneously. To process pages in parallel, you need **separate pipeline instances**, each with its own copy of the models in VRAM.

| Strategy | VRAM Needed | Throughput | How |
|----------|-------------|------------|-----|
| **1 instance, 1 GPU** | ~22 GB | ~0.9 pages/sec | Default setup |
| **2 instances, 1 GPU** | ~44 GB | ~1.7 pages/sec | Only on 80GB GPUs |
| **1 instance per GPU, 4 GPUs** | ~22 GB each | ~3.6 pages/sec | `DEVICE=gpu:0,1,2,3` |
| **4 instances per GPU, 4 GPUs** | ~88 GB each | ~4 pages/sec* | Multi-process deployment |

*Diminishing returns — each instance contends for GPU compute. Benchmarks from PaddleOCR team on A100x4: 16 concurrent connections achieved 4.05 req/sec with 3.87s avg latency.

### What this means for a large PDF (e.g., 500-page medical book)

With a single pipeline instance on A100:
- **Time**: ~500 × 1.12s = **~9.3 minutes**
- **VRAM**: ~22 GB constant (does not grow with pages)
- **RAM**: Grows as results accumulate (markdown + base64 images for all pages)
- **Response size**: Could be very large — potentially hundreds of MB of JSON with base64 images

With 4 GPUs (1 instance each):
- **Time**: ~500 / 4 × 1.12s = **~2.3 minutes**
- **VRAM**: ~22 GB per GPU

### Large file considerations

The current API processes PDFs **synchronously** — the client must wait for the entire response. For large books:

- **HTTP timeout risk**: A 500-page book takes ~10 minutes. Most HTTP clients/proxies timeout at 30-60 seconds.
- **Memory spike**: All page results + base64 images accumulate in RAM before the response is sent.
- **No progress feedback**: The client has no idea how far along processing is.

**For production with large files**, you should consider adding:
- An async job queue (submit file → get job ID → poll for status → fetch results per page)
- Paginated result retrieval instead of returning everything at once
- Streaming the file to disk on upload instead of buffering in memory

The current implementation works well for **single pages, short documents (< 20 pages), and prototyping**. For full book processing, wrap it with a task queue (e.g., Celery + Redis, or a simple in-process job system).

## GPU Machine Recommendations

### Decision Matrix

| Your Use Case | Recommended GPU | Why |
|---------------|-----------------|-----|
| **Single pages / short docs** | T4 (16 GB) with mobile models | Cheap, fast enough at ~0.6s/page |
| **Medical books, max accuracy** | A100 40GB | Server models fit comfortably, ~1.1s/page |
| **Large batches, many concurrent users** | A100 80GB or multi-GPU | Room for 2+ instances, or multi-GPU parallelism |
| **Chart-heavy documents** | A100 80GB | Chart models push VRAM to ~37 GB |
| **Budget production** | L4 (24 GB) | Server models fit, good price/perf on GCP |

### Cloud Provider Instances

| Provider | Instance | GPU | Best For |
|----------|----------|-----|----------|
| **AWS** | `g5.xlarge` | 1x A10G 24GB | Single-instance server models |
| **AWS** | `p4d.24xlarge` | 8x A100 40GB | High-throughput batch processing |
| **GCP** | `a2-highgpu-1g` | 1x A100 40GB | Single-instance, full accuracy |
| **GCP** | `g2-standard-4` | 1x L4 24GB | Budget production |
| **Lambda Labs** | A100 instances | 1-8x A100 | Flexible, good pricing |

### Multi-GPU Setup

Set `DEVICE=gpu:0,1,2,3` in `.env`. The pipeline creates one instance per GPU and distributes pages across them automatically.

## Configuration

All settings can be configured via environment variables (see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `DEVICE` | `gpu` | Device: `gpu`, `gpu:0`, `gpu:0,1,2,3`, or `cpu` |
| `LAYOUT_MODEL` | `PP-DocLayout-L` | Layout detection model (L=large/accurate, S=small/fast) |
| `TEXT_DET_MODEL` | `PP-OCRv5_server_det` | Text detection model |
| `TEXT_REC_MODEL` | `PP-OCRv5_server_rec` | Text recognition model |
| `USE_TABLE_RECOGNITION` | `true` | Enable table structure recognition |
| `USE_FORMULA_RECOGNITION` | `true` | Enable formula/equation recognition |
| `USE_CHART_RECOGNITION` | `true` | Enable chart-to-table conversion (adds ~16 GB VRAM) |
| `USE_DOC_ORIENTATION_CLASSIFY` | `true` | Auto-detect and correct page rotation |
| `USE_DOC_UNWARPING` | `true` | Correct perspective distortion |
| `MAX_UPLOAD_SIZE_MB` | `100` | Maximum upload file size |

## Performance Reference

| GPU | Config | VRAM | Speed | Notes |
|-----|--------|------|-------|-------|
| A100 | Server (default) | ~22 GB | ~1.12 sec/page | Best accuracy |
| A100 | Server + charts | ~37 GB | ~1.38 sec/page | Needs 40GB+ |
| A100 | Lightweight | ~7.5 GB | ~0.61 sec/page | Good for high throughput |
| V100 | Server | ~22 GB | ~1.77 sec/page | Older but capable |
| CPU | Server | N/A | ~3.74 sec/page | Not recommended for production |
