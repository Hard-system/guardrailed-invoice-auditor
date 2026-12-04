"""Local, CPU-only Docling conversion. Upload validation belongs to the API."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any
from zipfile import ZipFile

from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException

from ..config import Settings

# Deployment limits may be changed here without changing the service API.
MAX_MARKDOWN_CHARS = 200_000
MAX_DOCUMENT_CHARS = 200_000
MAX_PAGES = 100
MAX_RELATIONSHIP_BYTES = 2_000_000


class Parser:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._converter: Any = None
        self._semaphore = asyncio.Semaphore(1)
        # A cancelled await must not allow concurrent access to the converter.
        self._lock = threading.Lock()

    async def parse(self, path: Path) -> dict:
        if not isinstance(path, Path):
            raise TypeError("Parser requires a local pathlib.Path")
        async with self._semaphore:
            task = asyncio.create_task(asyncio.to_thread(self._parse, path))
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                try:
                    await asyncio.shield(task)
                finally:
                    raise

    def _parse(self, path: Path) -> dict:
        with self._lock:
            path = path.resolve(strict=True)
            if not path.is_file() or path.suffix.lower() not in {
                ".pdf",
                ".docx",
                ".png",
                ".jpg",
                ".jpeg",
            }:
                raise ValueError("Unsupported local document")
            if path.suffix.lower() == ".docx":
                # Reject all external relationships, including linked images,
                # templates and hyperlinks, before python-docx sees the package.
                with ZipFile(path) as archive:
                    total = 0
                    for entry in archive.infolist():
                        if not entry.filename.lower().endswith(".rels"):
                            continue
                        total += entry.file_size
                        if total > MAX_RELATIONSHIP_BYTES:
                            raise ValueError("DOCX relationships exceed size limit")
                        try:
                            root = ElementTree.fromstring(archive.read(entry), forbid_dtd=True)
                        except (ElementTree.ParseError, DefusedXmlException) as error:
                            raise ValueError("Invalid DOCX relationship XML or declarations forbidden") from error
                        for relationship in root.iter():
                            if (
                                relationship.attrib.get("TargetMode", "").lower()
                                == "external"
                            ):
                                raise ValueError(
                                    "External DOCX relationships forbidden"
                                )

            if self._converter is None:
                configured = self.settings.docling_artifacts_path
                artifacts = (
                    Path(configured).resolve(strict=True) if configured else None
                )
                if artifacts is not None and not artifacts.is_dir():
                    raise ValueError("DOCLING_ARTIFACTS_PATH must be a directory")
                if not self.settings.allow_model_downloads and artifacts is None:
                    raise ValueError("Offline Docling requires DOCLING_ARTIFACTS_PATH")
                from docling.datamodel.accelerator_options import (
                    AcceleratorDevice,
                    AcceleratorOptions,
                )
                from docling.datamodel.base_models import InputFormat
                from docling.datamodel.pipeline_options import (
                    LayoutObjectDetectionOptions,
                    PdfPipelineOptions,
                    PipelineOptions,
                    TesseractCliOcrOptions,
                )
                from docling.document_converter import (
                    DocumentConverter,
                    ImageFormatOption,
                    PdfFormatOption,
                    WordFormatOption,
                )

                layout_options = LayoutObjectDetectionOptions.from_preset(
                    "layout_heron_default"
                )
                if artifacts is not None:
                    # Explicit local artifacts prevent the selected layout/table
                    # models from taking their automatic download branches.
                    layout = artifacts / layout_options.model_spec.repo_id.replace(
                        "/", "--"
                    )
                    table = (
                        artifacts
                        / "docling-project--docling-models"
                        / "model_artifacts"
                        / "tableformer"
                        / "accurate"
                    )
                    for directory, configs in (
                        (layout, ("config.json", "preprocessor_config.json")),
                        (table, ("tm_config.json",)),
                    ):
                        weights = any(
                            p.is_file() and p.stat().st_size > 0
                            for pattern in ("*.safetensors", "*.bin", "*.pt", "*.pth")
                            for p in directory.rglob(pattern)
                        )
                        if (
                            not all(
                                (directory / config).is_file() for config in configs
                            )
                            or not weights
                        ):
                            raise ValueError(
                                f"Missing local Docling artifacts in {directory}"
                            )
                options = PdfPipelineOptions(
                    artifacts_path=artifacts,
                    enable_remote_services=False,
                    enable_external_plugins=False,
                    accelerator_options=AcceleratorOptions(
                        device=AcceleratorDevice.CPU, num_threads=2
                    ),
                    do_ocr=True,
                    ocr_options=TesseractCliOcrOptions(lang=["eng"]),
                    do_table_structure=True,
                    layout_options=layout_options,
                    generate_page_images=False,
                    generate_picture_images=False,
                    do_picture_description=False,
                    do_picture_classification=False,
                )
                self._converter = DocumentConverter(
                    allowed_formats=[
                        InputFormat.PDF,
                        InputFormat.DOCX,
                        InputFormat.IMAGE,
                    ],
                    format_options={
                        InputFormat.PDF: PdfFormatOption(pipeline_options=options),
                        InputFormat.IMAGE: ImageFormatOption(pipeline_options=options),
                        InputFormat.DOCX: WordFormatOption(
                            pipeline_options=PipelineOptions(
                                enable_remote_services=False,
                                enable_external_plugins=False,
                            )
                        ),
                    },
                )

            from docling.datamodel.base_models import ConversionStatus

            result = self._converter.convert(path, max_num_pages=MAX_PAGES)
            if result.status != ConversionStatus.SUCCESS:
                raise ValueError("Document conversion did not fully succeed")
            if len(result.document.pages) > MAX_PAGES:
                raise ValueError("Document exceeds page limit")
            markdown = result.document.export_to_markdown()
            if len(markdown) > MAX_MARKDOWN_CHARS:
                raise ValueError("Document markdown exceeds character limit")
            document = result.document.export_to_dict()
            if (
                len(
                    json.dumps(
                        document,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                )
                > MAX_DOCUMENT_CHARS
            ):
                raise ValueError("Serialized document exceeds character limit")
            return {"markdown": markdown, "document": document}
