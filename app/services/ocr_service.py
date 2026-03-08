import base64
import io
import logging
import uuid
from pathlib import Path

from app.config import settings
from app.models.schemas import OCRResponse, PageResult, Region

logger = logging.getLogger(__name__)

# Region types that are visual and should get a base64 crop
TEXT_TYPES = {"text", "title", "header", "footer", "reference", "paragraph"}


class OCRService:
    def __init__(self):
        self.pipeline = None

    def initialize(self):
        from paddleocr import PPStructureV3

        logger.info("Initializing PP-StructureV3 pipeline on device=%s", settings.DEVICE)
        self.pipeline = PPStructureV3(
            device=settings.DEVICE,
            use_doc_orientation_classify=settings.USE_DOC_ORIENTATION_CLASSIFY,
            use_doc_unwarping=settings.USE_DOC_UNWARPING,
            use_table_recognition=settings.USE_TABLE_RECOGNITION,
            use_formula_recognition=settings.USE_FORMULA_RECOGNITION,
            use_chart_recognition=settings.USE_CHART_RECOGNITION,
            use_seal_recognition=settings.USE_SEAL_RECOGNITION,
            use_textline_orientation=settings.USE_TEXTLINE_ORIENTATION,
            layout_detection_model_name=settings.LAYOUT_MODEL,
            text_detection_model_name=settings.TEXT_DET_MODEL,
            text_recognition_model_name=settings.TEXT_REC_MODEL,
        )
        logger.info("PP-StructureV3 pipeline initialized successfully")

    @property
    def is_ready(self) -> bool:
        return self.pipeline is not None

    def _image_to_base64(self, image) -> str:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def _get_source_image(self, res):
        """Get the preprocessed source image from the result."""
        if not hasattr(res, "img") or not res.img:
            return None
        img_data = res.img
        if isinstance(img_data, dict):
            return img_data.get("preprocessed_img")
        return img_data

    def _crop_region(self, res, bbox: list[float]) -> str | None:
        """Crop a region from the result image and return as base64."""
        try:
            img = self._get_source_image(res)
            if img is None:
                return None

            from PIL import Image
            import numpy as np

            if isinstance(img, np.ndarray):
                img = Image.fromarray(img)
            x1, y1, x2, y2 = [int(c) for c in bbox]
            cropped = img.crop((x1, y1, x2, y2))
            return self._image_to_base64(cropped)
        except Exception as e:
            logger.warning("Failed to crop region at %s: %s", bbox, e)
            return None

    def _extract_regions(self, res, page_number: int) -> list[Region]:
        regions = []
        json_data = res.json
        if not json_data:
            return regions

        inner = json_data.get("res", json_data)
        parsing_list = inner.get("parsing_res_list", [])
        table_res_list = inner.get("table_res_list", [])

        # Build a lookup of table HTML by matching bounding boxes
        table_htmls = []
        for t in table_res_list:
            table_htmls.append(t.get("pred_html", ""))

        table_idx = 0

        for block in parsing_list:
            block_label = block.get("block_label", "unknown")
            block_bbox = block.get("block_bbox", [0, 0, 0, 0])
            block_content = block.get("block_content", "")
            block_id = block.get("block_id", 0)

            content = block_content if block_content else None
            image_base64 = None

            # For tables, attach the HTML from table_res_list
            if block_label == "table" and table_idx < len(table_htmls):
                content = table_htmls[table_idx]
                table_idx += 1

            # Crop visual regions (anything that's not plain text)
            if block_label not in TEXT_TYPES:
                image_base64 = self._crop_region(res, block_bbox)

            regions.append(
                Region(
                    region_id=f"p{page_number}_b{block_id}_{uuid.uuid4().hex[:8]}",
                    type=block_label,
                    bbox=block_bbox,
                    confidence=1.0,  # parsing_res_list doesn't include scores
                    content=content,
                    page_number=page_number,
                    image_base64=image_base64,
                )
            )

        return regions

    async def process_file(self, file_path: str) -> OCRResponse:
        if not self.is_ready:
            raise RuntimeError("OCR pipeline not initialized")

        path = Path(file_path)
        logger.info("Processing file: %s", path.name)

        output = self.pipeline.predict(str(path))

        pages: list[PageResult] = []
        markdown_list = []
        markdown_images: list[dict] = []

        for page_num, res in enumerate(output, start=1):
            md_info = res.markdown
            markdown_list.append(md_info)
            markdown_images.append(md_info.get("markdown_images", {}))

            page_md = md_info.get("markdown_texts", "")
            if isinstance(page_md, list):
                page_md = "\n".join(page_md)

            regions = self._extract_regions(res, page_num)

            pages.append(
                PageResult(
                    page_number=page_num,
                    markdown_text=page_md,
                    regions=regions,
                )
            )

        # concatenate_markdown_pages returns a MarkdownResult object, not a string
        concat_result = self.pipeline.concatenate_markdown_pages(markdown_list)
        if hasattr(concat_result, "markdown_texts"):
            full_markdown = concat_result.markdown_texts
        elif isinstance(concat_result, dict):
            full_markdown = concat_result.get("markdown_texts", "")
        else:
            full_markdown = str(concat_result)

        # Encode any extracted images as base64 in metadata
        images_meta = {}
        for page_imgs in markdown_images:
            for img_path, img_obj in page_imgs.items():
                try:
                    images_meta[img_path] = self._image_to_base64(img_obj)
                except Exception as e:
                    logger.warning("Failed to encode image %s: %s", img_path, e)

        return OCRResponse(
            markdown=full_markdown,
            pages=pages,
            total_pages=len(pages),
            metadata={
                "file_name": path.name,
                "images": images_meta,
            },
        )


ocr_service = OCRService()
