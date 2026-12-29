"""
跨领域多格式文档正文抽取器

原生支持：
- 纯文本 / Markdown / CSV / 代码（UTF-8-SIG + GB18030 中文编码自适应）；
- PDF (`pypdf`)；
- Word 段落与表格 (`python-docx`)；
- Excel 多工作表 (`openpyxl`)。
"""

from pathlib import Path
from typing import List

from app.utils.file_utils import IMAGE_EXTENSIONS, TEXT_EXTENSIONS, get_file_extension

MAX_EXTRACTED_TEXT_CHARS = 50000


def _read_plain_text_with_fallback(path: Path) -> str:
    """优先按 UTF-8 (含 BOM) 解码，失败则回退到 GB18030（兼容中文 Windows 导出的 CSV/TXT）"""
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def extract_text_from_file(file_path: str | Path, original_filename: str) -> str:
    """从本地文件提取真实正文文本，供附件问答与 RAG 切片入库共用"""
    path = Path(file_path)
    ext = get_file_extension(original_filename)

    if ext in TEXT_EXTENSIONS:
        content = _read_plain_text_with_fallback(path)
    elif ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if page_text:
                pages.append(f"[第 {idx} 页]\n{page_text}")
        content = "\n\n".join(pages) if pages else f"[扫描件或无文本层 PDF: {original_filename}]"
    elif ext == ".docx":
        from docx import Document as DocxDocument

        doc = DocxDocument(str(path))
        parts: List[str] = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                if any(cells):
                    parts.append(" | ".join(cells))
        content = "\n".join(parts) if parts else f"[空 Word 文档: {original_filename}]"
    elif ext == ".xlsx":
        from openpyxl import load_workbook

        wb = load_workbook(filename=str(path), read_only=True, data_only=True)
        sheet_blocks: List[str] = []
        try:
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                rows_str: List[str] = []
                for row in ws.iter_rows(max_row=200, values_only=True):
                    vals = ["" if v is None else str(v).strip() for v in row]
                    if any(vals):
                        rows_str.append(" | ".join(vals))
                if rows_str:
                    sheet_blocks.append(f"### 工作表: {sheet_name}\n" + "\n".join(rows_str))
        finally:
            wb.close()
        content = "\n\n".join(sheet_blocks) if sheet_blocks else f"[空 Excel 表格: {original_filename}]"
    elif ext in IMAGE_EXTENSIONS:
        content = f"[图片附件: {original_filename}]"
    else:
        content = f"[二进制文档附件: {original_filename}，建议转换为 PDF/DOCX/XLSX 获取全文解析]"

    if len(content) > MAX_EXTRACTED_TEXT_CHARS:
        content = content[:MAX_EXTRACTED_TEXT_CHARS] + "\n...[内容超长已截断]"
    return content
