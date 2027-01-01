"""Local, provenance-first document storage for Malbit cited chat.

The knowledge base is deliberately smaller than a general document platform:
it copies a user-selected file into Malbit's managed Application Support
directory, extracts bounded text segments locally, and records enough locator
metadata for every quoted span to be opened and checked later.  It never
downloads a parser, starts a service, or treats an extracted index as the
source of truth.

The copied original and ``manifest.json`` are authoritative.  ``segments`` and
the human-readable ``content.md`` projection are derived and can be rebuilt.
Imports are staged in a sibling directory and renamed only after every file
has been flushed, so a crash cannot expose a half-imported source as ready.
"""
from __future__ import annotations

import csv
import hashlib
import html.parser
import io
import json
import os
import re
import stat
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


KNOWLEDGE_SCHEMA_VERSION = 1
DEFAULT_MAX_SOURCE_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_EXTRACTED_CHARS = 12 * 1024 * 1024
DEFAULT_MAX_SEGMENTS = 20_000
MAX_SEGMENT_CHARS = 1_600
MAX_PROJECT_INSTRUCTIONS_CHARS = 10_000
MAX_ARCHIVE_MEMBER_BYTES = 32 * 1024 * 1024
MAX_ARCHIVE_TOTAL_BYTES = 128 * 1024 * 1024
# Includes empty cells, sparse row gaps and repeated XML rows across all sheets.
# Larger worksheets require a smaller export; never silently truncate evidence.
MAX_XLSX_CELL_WORK = 2_000_000
MANIFEST_NAME = "manifest.json"
SEGMENTS_NAME = "segments.jsonl"
MARKDOWN_NAME = "content.md"
PROJECT_NAME = "project.json"
MAX_METADATA_BYTES = 1024 * 1024

_TEXT_EXTENSIONS = frozenset({".txt", ".md", ".markdown", ".csv", ".json", ".html", ".htm"})
_OPENXML_EXTENSIONS = frozenset({".docx", ".xlsx", ".pptx"})
_OPTIONAL_EXTENSIONS = frozenset({".pdf"})
SUPPORTED_EXTENSIONS = _TEXT_EXTENSIONS | _OPENXML_EXTENSIONS | _OPTIONAL_EXTENSIONS
_SOURCE_ID_RE = re.compile(r"^src_[0-9a-f]{24}$")


class KnowledgeBaseError(RuntimeError):
    """Base class for local knowledge-base refusals."""


class KnowledgeScopeError(KnowledgeBaseError):
    """A read or delete did not name an explicit project/source scope."""


class KnowledgeImportError(KnowledgeBaseError):
    """A selected file is unsafe, unsupported, malformed, or too large."""


class KnowledgeParserUnavailable(KnowledgeImportError):
    """Only the selected format is unavailable; other formats still work."""


class KnowledgeWorkCancelled(KnowledgeBaseError):
    """Optional integrity/retrieval work yielded to authoritative capture."""


def _check_cancelled(cancelled=None) -> None:
    if callable(cancelled) and cancelled():
        raise KnowledgeWorkCancelled("knowledge work was cancelled")


def _remove_private_tree(path: str, *, cancelled=None) -> None:
    """Remove one Malbit-owned hidden work tree with capture checkpoints.

    ``shutil.rmtree`` cannot yield once it starts.  Knowledge work is optional,
    so each individual unlink/rmdir is instead bounded by a cancellation check.
    A cancelled pass leaves only a hidden staging/tombstone tree; canonical
    source names have already been either unpublished or never published.
    """
    try:
        root_info = os.lstat(path)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise KnowledgeBaseError(f"cannot inspect knowledge work tree: {exc}") from exc
    if stat.S_ISLNK(root_info.st_mode) or not stat.S_ISDIR(root_info.st_mode):
        raise KnowledgeBaseError("knowledge work tree is unsafe")
    for directory, child_dirs, files in os.walk(path, topdown=False, followlinks=False):
        _check_cancelled(cancelled)
        for name in files:
            _check_cancelled(cancelled)
            child = os.path.join(directory, name)
            try:
                info = os.lstat(child)
                if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
                    raise KnowledgeBaseError("knowledge work file is unsafe")
                os.unlink(child)
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise KnowledgeBaseError(
                    f"cannot remove knowledge work file: {exc}") from exc
        for name in child_dirs:
            _check_cancelled(cancelled)
            child = os.path.join(directory, name)
            try:
                info = os.lstat(child)
                if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
                    raise KnowledgeBaseError("knowledge work directory is unsafe")
                os.rmdir(child)
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise KnowledgeBaseError(
                    f"cannot remove knowledge work directory: {exc}") from exc
    _check_cancelled(cancelled)
    try:
        os.rmdir(path)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise KnowledgeBaseError(f"cannot remove knowledge work tree: {exc}") from exc


def _cleanup_hidden_source_work(sources_dir: str, *, cancelled=None) -> None:
    """Resume interrupted import/delete cleanup while the caller is idle."""
    if not _safe_directory(
            sources_dir, "knowledge sources directory", missing_ok=True):
        return
    for name in sorted(os.listdir(sources_dir)):
        _check_cancelled(cancelled)
        if not name.startswith((".import-", ".delete-")):
            continue
        _remove_private_tree(os.path.join(sources_dir, name), cancelled=cancelled)


@dataclass(frozen=True)
class Segment:
    segment_id: str
    text: str
    locator: dict

    def to_dict(self) -> dict:
        return {
            "segment_id": self.segment_id,
            "text": self.text,
            "locator": dict(self.locator),
        }


def _markdown_locator(locator: dict) -> str:
    """Render a stable, human-readable locator for the derived projection."""
    kind = str(locator.get("kind") or "source")
    if kind == "lines":
        start = locator.get("line_start")
        end = locator.get("line_end")
        return f"Lines {start}–{end}" if start != end else f"Line {start}"
    if kind == "docx_paragraph":
        return f"Word paragraph {locator.get('paragraph')}"
    if kind == "docx_table_row":
        return (f"Word table {locator.get('table')}, row "
                f"{locator.get('row')}")
    if kind == "xlsx_range":
        return f"Excel · {locator.get('sheet')}!{locator.get('range')}"
    if kind == "pptx_shape":
        return (f"PowerPoint slide {locator.get('slide')}, item "
                f"{locator.get('shape')}")
    if kind == "pdf_page":
        page = locator.get("page")
        start = locator.get("char_start")
        end = locator.get("char_end")
        suffix = f", characters {start}–{end}" if start is not None else ""
        return f"PDF page {page}{suffix}"
    return kind.replace("_", " ").strip().title() or "Source"


def _derived_markdown(title: str, segments: Iterable[Segment]) -> bytes:
    """A portable review projection; retrieval still uses exact JSON locators."""
    safe_title = str(title or "Document").replace("\r", " ").replace("\n", " ").strip()
    lines = [
        f"# {safe_title}",
        "",
        "_Derived locally by Malbit. The managed original remains authoritative._",
        "",
    ]
    for segment in segments:
        lines.extend((f"## {_markdown_locator(segment.locator)}", ""))
        text = str(segment.text or "").replace("\r\n", "\n").replace("\r", "\n")
        lines.extend("> " + line if line else ">" for line in text.split("\n"))
        lines.append("")
    return ("\n".join(lines).rstrip() + "\n").encode("utf-8")


def _fsync_directory(path: str) -> None:
    """Best-effort directory durability; unsupported filesystems may refuse."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _safe_directory(path: str, label: str, *, create: bool = False,
                    missing_ok: bool = False, private: bool = False) -> bool:
    """Validate every path component without accepting symbolic links.

    Knowledge documents are private copies.  A symlink at the managed root (or
    at any directory below it) must therefore fail closed instead of quietly
    redirecting a first write outside Malbit's Application Support directory.
    Missing components are created one at a time only when explicitly asked.
    """
    absolute = os.path.abspath(path)
    chain: list[str] = []
    current = absolute
    while True:
        chain.append(current)
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent

    for component in reversed(chain):
        try:
            info = os.lstat(component)
        except FileNotFoundError:
            if not create:
                if missing_ok:
                    return False
                raise KnowledgeBaseError(f"{label} is unavailable")
            try:
                os.mkdir(component, mode=0o700)
            except FileExistsError:
                pass
            except OSError as exc:
                raise KnowledgeBaseError(
                    f"cannot create {label}: {exc}") from exc
            try:
                info = os.lstat(component)
            except OSError as exc:
                raise KnowledgeBaseError(
                    f"cannot validate {label}: {exc}") from exc
        except OSError as exc:
            raise KnowledgeBaseError(f"cannot validate {label}: {exc}") from exc
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            raise KnowledgeBaseError(f"{label} is unsafe")

    if os.name == "nt":
        # Windows cannot os.open() a directory (PermissionError) and has no fchmod;
        # the lstat chain above already refused links and non-directories.
        return True

    flags = os.O_RDONLY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(absolute, flags)
    except OSError as exc:
        raise KnowledgeBaseError(f"cannot open {label} safely: {exc}") from exc
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISDIR(info.st_mode):
            raise KnowledgeBaseError(f"{label} is unsafe")
        if private:
            try:
                os.fchmod(descriptor, 0o700)
            except (AttributeError, OSError) as exc:
                raise KnowledgeBaseError(
                    f"cannot protect {label}: {exc}") from exc
    finally:
        os.close(descriptor)
    return True


def _regular_file_exists(path: str, label: str, *, missing_ok: bool = False) -> bool:
    """Return whether ``path`` is a regular file, rejecting symlinks/devices."""
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        if missing_ok:
            return False
        raise KnowledgeBaseError(f"{label} is unavailable")
    except OSError as exc:
        raise KnowledgeBaseError(f"cannot inspect {label}: {exc}") from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise KnowledgeBaseError(f"{label} is unsafe")
    return True


def _atomic_json(path: str, payload: dict, *, cancelled=None) -> None:
    """Replace one metadata file atomically, yielding before publication.

    Cancellation is deliberately checked both before staging and immediately
    before ``os.replace``.  Once the replace wins it is a complete commit and
    the caller must report that result rather than pretending the mutation was
    deferred.
    """
    _check_cancelled(cancelled)
    parent = os.path.dirname(path)
    _safe_directory(parent, "knowledge metadata directory")
    fd, temporary = tempfile.mkstemp(prefix=".write-", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True,
                      indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        _check_cancelled(cancelled)
        os.replace(temporary, path)
        _fsync_directory(parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _read_json(path: str) -> dict:
    flags = os.O_RDONLY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor: int | None = None
    try:
        descriptor = os.open(path, flags)
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise KnowledgeBaseError("knowledge metadata is not a regular file")
        if info.st_size > MAX_METADATA_BYTES:
            raise KnowledgeBaseError("knowledge metadata exceeds the safety limit")
        with os.fdopen(descriptor, encoding="utf-8") as handle:
            descriptor = None
            value = json.load(handle)
    except KnowledgeBaseError:
        raise
    except (OSError, ValueError) as exc:
        raise KnowledgeBaseError(f"cannot read knowledge metadata: {exc}") from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)
    if not isinstance(value, dict):
        raise KnowledgeBaseError("knowledge metadata is not an object")
    return value


def _write_private_bytes(path: str, payload: bytes, *, cancelled=None) -> None:
    """Write one staging artifact durably while remaining preemptible.

    These files are not canonical until the containing import directory is
    renamed into the source namespace.  A cancellation at any checkpoint
    therefore leaves only staging bytes, which ``import_file`` removes in its
    ``finally`` block.
    """
    _check_cancelled(cancelled)
    with open(path, "wb") as handle:
        for offset in range(0, len(payload), 1024 * 1024):
            _check_cancelled(cancelled)
            handle.write(payload[offset:offset + 1024 * 1024])
        handle.flush()
        os.fsync(handle.fileno())
    os.chmod(path, 0o600)


def _project_id(value: object) -> str:
    project_id = str(value or "").strip()
    if not project_id:
        raise KnowledgeScopeError("knowledge access requires a project_id")
    if len(project_id) > 200 or any(ord(char) < 32 for char in project_id):
        raise KnowledgeScopeError("project_id is malformed")
    return project_id


def _project_key(project_id: str) -> str:
    return hashlib.sha256(project_id.encode("utf-8")).hexdigest()[:32]


def _source_id(value: object) -> str:
    source_id = str(value or "").strip()
    if not _SOURCE_ID_RE.fullmatch(source_id):
        raise KnowledgeScopeError("source_id is malformed")
    return source_id


def _safe_display_name(name: str) -> str:
    cleaned = "".join(char for char in name if ord(char) >= 32)
    return cleaned[:255] or "document"


def _read_selected_file(path: str, maximum: int, *,
                        cancelled=None) -> tuple[bytes, os.stat_result]:
    """Read one regular, non-symlink file through the descriptor we inspect."""
    if not path:
        raise KnowledgeImportError("knowledge import requires a file path")
    flags = os.O_RDONLY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise KnowledgeImportError(f"cannot open selected file: {exc}") from exc
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise KnowledgeImportError("selected source is not a regular file")
        if info.st_size <= 0:
            raise KnowledgeImportError("selected source is empty")
        if info.st_size > maximum:
            raise KnowledgeImportError(
                f"selected source exceeds the {maximum}-byte import limit")
        chunks: list[bytes] = []
        total = 0
        while True:
            _check_cancelled(cancelled)
            chunk = os.read(descriptor, min(1024 * 1024, maximum + 1 - total))
            if not chunk:
                break
            total += len(chunk)
            if total > maximum:
                raise KnowledgeImportError(
                    f"selected source exceeds the {maximum}-byte import limit")
            chunks.append(chunk)
        return b"".join(chunks), info
    finally:
        os.close(descriptor)


def _regular_file_digest(path: str, label: str, *, cancelled=None) -> tuple[str, int]:
    """Hash one stable regular file without following its final symlink."""
    flags = os.O_RDONLY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise KnowledgeBaseError(f"{label} cannot be opened safely: {exc}") from exc
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise KnowledgeBaseError(f"{label} is not a regular file")
        digest = hashlib.sha256()
        total = 0
        while True:
            if callable(cancelled) and cancelled():
                raise KnowledgeWorkCancelled("knowledge work was cancelled")
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
        after = os.fstat(descriptor)
        if (
            before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns
        ) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns
        ) or total != after.st_size:
            raise KnowledgeBaseError(f"{label} changed while it was being checked")
        return digest.hexdigest(), total
    finally:
        os.close(descriptor)


def _decode_text(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise KnowledgeImportError(
            "text sources must be UTF-8; convert this file and try again") from exc


def _archive_guard(data: bytes, extension: str, *, cancelled=None) -> None:
    """Reject archive bombs, encrypted members, and external relationships."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except (OSError, zipfile.BadZipFile) as exc:
        raise KnowledgeImportError(f"{extension} is not a valid OpenXML file") from exc
    total = 0
    with archive:
        names = set(archive.namelist())
        required = {
            ".docx": "word/document.xml",
            ".xlsx": "xl/workbook.xml",
            ".pptx": "ppt/presentation.xml",
        }[extension]
        if required not in names:
            raise KnowledgeImportError(f"{extension} is missing {required}")
        for member in archive.infolist():
            _check_cancelled(cancelled)
            if member.flag_bits & 0x1:
                raise KnowledgeImportError("encrypted archive members are not supported")
            if member.file_size > MAX_ARCHIVE_MEMBER_BYTES:
                raise KnowledgeImportError("an archive member exceeds the extraction limit")
            total += member.file_size
            if total > MAX_ARCHIVE_TOTAL_BYTES:
                raise KnowledgeImportError("expanded archive exceeds the extraction limit")
            # Relationships may point at templates, remote images, or URLs.
            # No parser is allowed to follow them, and rejecting rather than
            # silently fetching keeps the zero-egress rule mechanically true.
            if member.filename.endswith(".rels"):
                raw = archive.read(member)
                if b'TargetMode="External"' in raw or b"TargetMode='External'" in raw:
                    raise KnowledgeImportError(
                        "documents with external relationships are not supported")


def _bounded_segments(rows: Iterable[tuple[str, dict]], *,
                      cancelled=None) -> list[Segment]:
    """Normalize/chunk extracted rows while retaining exact local locators."""
    out: list[Segment] = []
    extracted_chars = 0
    for raw_text, raw_locator in rows:
        _check_cancelled(cancelled)
        text = str(raw_text or "").strip()
        if not text:
            continue
        for offset in range(0, len(text), MAX_SEGMENT_CHARS):
            piece = text[offset:offset + MAX_SEGMENT_CHARS].strip()
            if not piece:
                continue
            extracted_chars += len(piece)
            if extracted_chars > DEFAULT_MAX_EXTRACTED_CHARS:
                raise KnowledgeImportError("extracted text exceeds the safety limit")
            if len(out) >= DEFAULT_MAX_SEGMENTS:
                raise KnowledgeImportError("document contains too many text segments")
            locator = dict(raw_locator)
            if len(text) > MAX_SEGMENT_CHARS:
                locator.update({
                    "char_start": offset,
                    "char_end": min(len(text), offset + MAX_SEGMENT_CHARS),
                })
            digest = hashlib.sha256(
                (json.dumps(locator, sort_keys=True, ensure_ascii=False) + "\0" + piece)
                .encode("utf-8")
            ).hexdigest()[:12]
            out.append(Segment(
                segment_id=f"seg_{len(out):06d}_{digest}",
                text=piece,
                locator=locator,
            ))
    if not out:
        raise KnowledgeImportError("the selected document contains no extractable text")
    return out


def _plain_rows(text: str) -> Iterable[tuple[str, dict]]:
    lines = text.splitlines()
    start = None
    block: list[str] = []
    for index, line in enumerate(lines, start=1):
        if line.strip():
            if start is None:
                start = index
            block.append(line)
            continue
        if block:
            yield "\n".join(block), {
                "kind": "lines", "line_start": start, "line_end": index - 1,
            }
            start, block = None, []
    if block:
        yield "\n".join(block), {
            "kind": "lines", "line_start": start, "line_end": len(lines),
        }


def _csv_rows(text: str) -> Iterable[tuple[str, dict]]:
    reader = csv.reader(io.StringIO(text))
    for row_number, row in enumerate(reader, start=1):
        values = [cell.strip() for cell in row]
        if any(values):
            yield " | ".join(values), {"kind": "csv_row", "row": row_number}


def _json_rows(text: str) -> Iterable[tuple[str, dict]]:
    try:
        payload = json.loads(text)
    except ValueError as exc:
        raise KnowledgeImportError(f"invalid JSON: {exc}") from exc

    def walk(value, pointer: str):
        if isinstance(value, dict):
            for key, child in value.items():
                escaped = str(key).replace("~", "~0").replace("/", "~1")
                yield from walk(child, f"{pointer}/{escaped}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                yield from walk(child, f"{pointer}/{index}")
        else:
            rendered = json.dumps(value, ensure_ascii=False)
            yield rendered, {"kind": "json_pointer", "pointer": pointer or "/"}

    yield from walk(payload, "")


class _HTMLBlocks(html.parser.HTMLParser):
    _BREAKS = frozenset({"p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "br"})

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks: list[str] = []
        self.current: list[str] = []
        self.ignored = 0

    def handle_starttag(self, tag, attrs):
        lowered = tag.lower()
        if lowered in ("script", "style", "noscript"):
            self.ignored += 1
        elif lowered in self._BREAKS:
            self._flush()

    def handle_endtag(self, tag):
        lowered = tag.lower()
        if lowered in ("script", "style", "noscript"):
            self.ignored = max(0, self.ignored - 1)
        elif lowered in self._BREAKS:
            self._flush()

    def handle_data(self, data):
        if not self.ignored and data.strip():
            self.current.append(data.strip())

    def close(self):
        super().close()
        self._flush()

    def _flush(self):
        text = " ".join(self.current).strip()
        if text:
            self.blocks.append(text)
        self.current = []


def _html_rows(text: str) -> Iterable[tuple[str, dict]]:
    parser = _HTMLBlocks()
    parser.feed(text)
    parser.close()
    for index, block in enumerate(parser.blocks, start=1):
        yield block, {"kind": "html_block", "block": index}


def _docx_rows(data: bytes) -> Iterable[tuple[str, dict]]:
    try:
        from docx import Document
    except ImportError as exc:
        raise KnowledgeParserUnavailable("DOCX parser is not installed") from exc
    try:
        document = Document(io.BytesIO(data))
    except Exception as exc:
        raise KnowledgeImportError(f"cannot parse DOCX: {exc}") from exc
    for index, paragraph in enumerate(document.paragraphs, start=1):
        if paragraph.text.strip():
            yield paragraph.text, {"kind": "docx_paragraph", "paragraph": index}
    for table_index, table in enumerate(document.tables, start=1):
        for row_index, row in enumerate(table.rows, start=1):
            values = [cell.text.strip() for cell in row.cells]
            if any(values):
                yield " | ".join(values), {
                    "kind": "docx_table_row", "table": table_index,
                    "row": row_index,
                }


def _xlsx_rows(data: bytes, *, cancelled=None) -> Iterable[tuple[str, dict]]:
    try:
        from openpyxl import load_workbook
        from openpyxl.utils import get_column_letter, coordinate_to_tuple, range_boundaries
        from openpyxl.xml.functions import iterparse
    except ImportError as exc:
        raise KnowledgeParserUnavailable("XLSX parser is not installed") from exc
    try:
        workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception as exc:
        raise KnowledgeImportError(f"cannot parse XLSX: {exc}") from exc
    try:
        # Check the exact relationship-resolved members the loaded reader uses,
        # before iter_rows can allocate rows or expand sparse coordinates.
        total_work = 0
        namespace = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
        for sheet in workbook.worksheets:
            dimensions = None
            row_index = row_count = cell_count = max_row = max_column = 0
            previous_row = 0
            column_index = 0
            parents = []
            with workbook._archive.open(sheet._worksheet_path) as source:
                for event, element in iterparse(source, events=("start", "end")):
                    _check_cancelled(cancelled)
                    if event == "start":
                        parent = parents[-1] if parents else None
                        parents.append(element.tag)
                        if (parent == namespace + "row" and element.tag != namespace + "c"):
                            raise KnowledgeImportError("XLSX row child coordinate is unsupported")
                        if (element.tag == namespace + "row" and parent != namespace + "sheetData"):
                            raise KnowledgeImportError("XLSX row coordinate is misplaced")
                        if element.tag == namespace + "dimension":
                            if parent != namespace + "worksheet":
                                raise KnowledgeImportError("XLSX dimension is misplaced")
                            if dimensions is not None or row_count:
                                raise KnowledgeImportError("XLSX dimension is repeated or misplaced")
                            bounds = range_boundaries(element.attrib.get("ref", ""))
                            if (any(value is None or value < 1 for value in bounds)
                                    or bounds[0] > bounds[2] or bounds[1] > bounds[3]):
                                raise KnowledgeImportError("XLSX dimension is invalid")
                            dimensions = bounds
                            max_column = max(max_column, bounds[2])
                            max_row = max(max_row, bounds[3])
                        elif element.tag == namespace + "row":
                            raw = element.attrib.get("r")
                            if raw is None:
                                row_index += 1
                            else:
                                try:
                                    row_index = int(raw)
                                except ValueError:
                                    number = float(raw)
                                    if not number.is_integer():
                                        raise KnowledgeImportError("XLSX row coordinate is invalid")
                                    row_index = int(number)
                            if row_index <= previous_row:
                                raise KnowledgeImportError("XLSX row coordinates are not increasing")
                            previous_row = row_index
                            if not 1 <= row_index <= 1_048_576:
                                raise KnowledgeImportError("XLSX row coordinate exceeds the limit")
                            row_count += 1
                            max_row = max(max_row, row_index)
                            column_index = 0
                            if dimensions and row_index > dimensions[3]:
                                raise KnowledgeImportError("XLSX row exceeds its declared dimension")
                        elif element.tag == namespace + "c":
                            previous_column = column_index
                            coordinate = element.attrib.get("r")
                            if coordinate:
                                cell_row, column_index = coordinate_to_tuple(coordinate)
                            else:
                                cell_row, column_index = row_index, column_index + 1
                            if column_index <= previous_column:
                                raise KnowledgeImportError("XLSX cell coordinates are not increasing")
                            if (cell_row != row_index or not 1 <= cell_row <= 1_048_576
                                    or not 1 <= column_index <= 16_384):
                                raise KnowledgeImportError("XLSX cell coordinate exceeds the limit")
                            if dimensions and (cell_row > dimensions[3] or column_index > dimensions[2]):
                                raise KnowledgeImportError("XLSX cell exceeds its declared dimension")
                            cell_count += 1
                            max_column = max(max_column, column_index)
                        if (max_row > 1_048_576 or max_column > 16_384
                                or total_work + max(max_row, row_count) * max(1, max_column)
                                + cell_count > MAX_XLSX_CELL_WORK):
                            raise KnowledgeImportError("XLSX worksheet work exceeds the safety limit; export a smaller worksheet")
                    else:
                        parents.pop()
                        element.clear()
            total_work += max(max_row, row_count) * max(1, max_column) + cell_count
        for sheet in workbook.worksheets:
            _check_cancelled(cancelled)
            for row_number, row in enumerate(sheet.iter_rows(values_only=True), start=1):
                _check_cancelled(cancelled)
                present = [(index, value) for index, value in enumerate(row, start=1)
                           if value is not None and str(value).strip()]
                if not present:
                    continue
                first, last = present[0][0], present[-1][0]
                yield " | ".join(str(value).strip() for _, value in present), {
                    "kind": "xlsx_range", "sheet": sheet.title,
                    "range": (f"{get_column_letter(first)}{row_number}:"
                              f"{get_column_letter(last)}{row_number}"),
                }
    finally:
        workbook.close()


def _pptx_rows(data: bytes) -> Iterable[tuple[str, dict]]:
    try:
        from pptx import Presentation
    except ImportError as exc:
        raise KnowledgeParserUnavailable("PPTX parser is not installed") from exc
    try:
        presentation = Presentation(io.BytesIO(data))
    except Exception as exc:
        raise KnowledgeImportError(f"cannot parse PPTX: {exc}") from exc
    for slide_index, slide in enumerate(presentation.slides, start=1):
        shape_index = 0
        for shape in slide.shapes:
            shape_index += 1
            text = str(getattr(shape, "text", "") or "").strip()
            if text:
                yield text, {
                    "kind": "pptx_shape", "slide": slide_index,
                    "shape": shape_index,
                }


def _pdf_rows(data: bytes) -> Iterable[tuple[str, dict]]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise KnowledgeParserUnavailable(
            "PDF text extraction is unavailable in this installation") from exc
    try:
        reader = PdfReader(io.BytesIO(data), strict=True)
        if reader.is_encrypted:
            raise KnowledgeImportError("encrypted PDFs are not supported")
        for page_number, page in enumerate(reader.pages, start=1):
            text = str(page.extract_text() or "").strip()
            if text:
                yield text, {"kind": "pdf_page", "page": page_number}
    except KnowledgeImportError:
        raise
    except Exception as exc:
        raise KnowledgeImportError(f"cannot parse PDF: {exc}") from exc


def _extract(extension: str, data: bytes, *, cancelled=None) -> list[Segment]:
    try:
        _check_cancelled(cancelled)
        if extension in _OPENXML_EXTENSIONS:
            _archive_guard(data, extension, cancelled=cancelled)
        if extension in (".txt", ".md", ".markdown"):
            rows = _plain_rows(_decode_text(data))
        elif extension == ".csv":
            rows = _csv_rows(_decode_text(data))
        elif extension == ".json":
            rows = _json_rows(_decode_text(data))
        elif extension in (".html", ".htm"):
            rows = _html_rows(_decode_text(data))
        elif extension == ".docx":
            rows = _docx_rows(data)
        elif extension == ".xlsx":
            rows = _xlsx_rows(data, cancelled=cancelled)
        elif extension == ".pptx":
            rows = _pptx_rows(data)
        elif extension == ".pdf":
            if not data.startswith(b"%PDF-"):
                raise KnowledgeImportError(
                    "selected .pdf does not have a PDF signature")
            rows = _pdf_rows(data)
        else:
            raise KnowledgeImportError(
                f"unsupported document type: {extension or '(none)'}")
        # Several parsers are generators, so their failures happen here rather
        # than where the generator object is constructed.
        return _bounded_segments(rows, cancelled=cancelled)
    except KnowledgeBaseError:
        raise
    except MemoryError:
        raise
    except Exception as exc:
        raise KnowledgeImportError(
            f"cannot parse {extension or 'document'} safely: "
            f"{type(exc).__name__}") from exc


class KnowledgeBase:
    """Managed source store and read-only retrieval adapter."""

    def __init__(self, root: str, *, max_source_bytes: int = DEFAULT_MAX_SOURCE_BYTES):
        self.root = os.path.abspath(root)
        self.projects_root = os.path.join(self.root, "projects")
        self.max_source_bytes = max(1, int(max_source_bytes))

    def _project_dir(self, project_id: str) -> str:
        return os.path.join(self.projects_root, _project_key(project_id))

    def _ensure_project_layout(self, project_id: str, *, create: bool) -> bool:
        paths = (
            (self.root, "knowledge root"),
            (self.projects_root, "knowledge projects directory"),
            (self._project_dir(project_id), "knowledge project directory"),
            (os.path.join(self._project_dir(project_id), "sources"),
             "knowledge sources directory"),
        )
        for path, label in paths:
            if not _safe_directory(
                    path, label, create=create, missing_ok=not create,
                    private=True):
                return False
        return True

    def _project_metadata(self, project_id: str, *, create: bool = False,
                          cancelled=None) -> dict | None:
        _check_cancelled(cancelled)
        directory = self._project_dir(project_id)
        path = os.path.join(directory, PROJECT_NAME)
        layout_exists = self._ensure_project_layout(project_id, create=create)
        if not layout_exists:
            return None
        if not _regular_file_exists(
                path, "knowledge project metadata", missing_ok=True):
            if not create:
                return None
            metadata = {
                "schema": KNOWLEDGE_SCHEMA_VERSION,
                "project_id": project_id,
                "instructions": "",
                "created_at": time.time(),
                "updated_at": time.time(),
            }
            _atomic_json(path, metadata, cancelled=cancelled)
            return metadata
        metadata = _read_json(path)
        _check_cancelled(cancelled)
        if metadata.get("project_id") != project_id:
            raise KnowledgeBaseError("project metadata identity mismatch")
        return metadata

    def set_project_instructions(self, project_id: str, instructions: str, *,
                                 cancelled=None) -> dict:
        _check_cancelled(cancelled)
        project_id = _project_id(project_id)
        instructions = str(instructions or "")
        if len(instructions) > MAX_PROJECT_INSTRUCTIONS_CHARS:
            raise KnowledgeBaseError(
                f"project instructions exceed {MAX_PROJECT_INSTRUCTIONS_CHARS} characters")
        metadata = dict(self._project_metadata(
            project_id, create=True, cancelled=cancelled) or {})
        metadata["instructions"] = instructions
        metadata["updated_at"] = time.time()
        _atomic_json(
            os.path.join(self._project_dir(project_id), PROJECT_NAME),
            metadata, cancelled=cancelled)
        return metadata

    def project(self, project_id: str, *, cancelled=None) -> dict | None:
        _check_cancelled(cancelled)
        project_id = _project_id(project_id)
        metadata = self._project_metadata(project_id, cancelled=cancelled)
        _check_cancelled(cancelled)
        return dict(metadata) if metadata else None

    def list_projects(self, *, project_ids: Iterable[str] = (),
                      all_projects: bool = False, cancelled=None) -> list[dict]:
        requested = tuple(project_ids)
        if not requested and not all_projects:
            raise KnowledgeScopeError(
                "listing projects requires project_ids or all_projects=true")
        projects = []
        for _, directory in self._iter_projects(requested, cancelled=cancelled):
            _check_cancelled(cancelled)
            projects.append(_read_json(os.path.join(directory, PROJECT_NAME)))
        projects.sort(key=lambda row: str(row.get("project_id") or ""))
        return projects

    def import_file(self, path: str, *, project_id: str,
                    title: str | None = None, cancelled=None) -> dict:
        _check_cancelled(cancelled)
        project_id = _project_id(project_id)
        selected = os.path.abspath(str(path or ""))
        if os.path.islink(selected):
            raise KnowledgeImportError("symbolic-link imports are not supported")
        extension = Path(selected).suffix.casefold()
        if extension not in SUPPORTED_EXTENSIONS:
            raise KnowledgeImportError(
                "supported document types are: " + ", ".join(sorted(SUPPORTED_EXTENSIONS)))
        data, info = _read_selected_file(
            selected, self.max_source_bytes, cancelled=cancelled)
        digest = hashlib.sha256(data).hexdigest()
        source_id = "src_" + hashlib.sha256(
            (project_id + "\0" + digest).encode("utf-8")
        ).hexdigest()[:24]
        segments = _extract(extension, data, cancelled=cancelled)
        _check_cancelled(cancelled)
        display_name = _safe_display_name(os.path.basename(selected))
        display_title = _safe_display_name(str(title or Path(display_name).stem))
        segments_payload = "".join(
            json.dumps(segment.to_dict(), ensure_ascii=False, sort_keys=True) + "\n"
            for segment in segments
        ).encode("utf-8")
        markdown_payload = _derived_markdown(display_title, segments)
        project = self._project_metadata(
            project_id, create=True, cancelled=cancelled)
        project_dir = self._project_dir(project_id)
        sources_dir = os.path.join(project_dir, "sources")
        _cleanup_hidden_source_work(sources_dir, cancelled=cancelled)
        target = os.path.join(sources_dir, source_id)
        if _safe_directory(
                target, "knowledge source directory", missing_ok=True):
            _check_cancelled(cancelled)
            manifest = _read_json(os.path.join(target, MANIFEST_NAME))
            if manifest.get("sha256") != digest:
                raise KnowledgeBaseError("source identity collision")
            self._verify_source_integrity(
                project_id, source_id, manifest, cancelled=cancelled)
            return {**manifest, "deduplicated": True}

        imported_at = time.time()
        manifest = {
            "schema": KNOWLEDGE_SCHEMA_VERSION,
            "status": "ready",
            "source_id": source_id,
            "source_type": "document",
            "project_id": project_id,
            "title": display_title,
            "original_filename": display_name,
            "original_path": "original" + extension,
            "extension": extension,
            "mime_hint": {
                ".txt": "text/plain", ".md": "text/markdown",
                ".markdown": "text/markdown", ".csv": "text/csv",
                ".json": "application/json", ".html": "text/html",
                ".htm": "text/html", ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                ".pdf": "application/pdf",
            }.get(extension, "application/octet-stream"),
            "sha256": digest,
            "size_bytes": len(data),
            "source_mtime_ns": int(info.st_mtime_ns),
            "segment_count": len(segments),
            "segments_sha256": hashlib.sha256(segments_payload).hexdigest(),
            "derived_markdown_path": MARKDOWN_NAME,
            "derived_markdown_sha256": hashlib.sha256(markdown_payload).hexdigest(),
            "imported_at": imported_at,
            "parser": "malbit-local-v1",
        }

        # Revalidate immediately before staging and publication.  This closes
        # the ordinary accidental-symlink window even if another local process
        # changed the managed tree while extraction was running.
        self._ensure_project_layout(project_id, create=False)
        _check_cancelled(cancelled)
        temporary = tempfile.mkdtemp(prefix=".import-", dir=sources_dir)
        _safe_directory(temporary, "knowledge import staging directory",
                        private=True)
        try:
            original_path = os.path.join(temporary, manifest["original_path"])
            _write_private_bytes(original_path, data, cancelled=cancelled)
            segments_path = os.path.join(temporary, SEGMENTS_NAME)
            _write_private_bytes(
                segments_path, segments_payload, cancelled=cancelled)
            markdown_path = os.path.join(temporary, MARKDOWN_NAME)
            _write_private_bytes(
                markdown_path, markdown_payload, cancelled=cancelled)
            _atomic_json(
                os.path.join(temporary, MANIFEST_NAME), manifest,
                cancelled=cancelled)
            _fsync_directory(temporary)
            self._ensure_project_layout(project_id, create=False)
            # This is the one source-publication boundary.  Cancellation is
            # checked immediately before the atomic rename; after it wins the
            # import is complete and must be reported as such.
            _check_cancelled(cancelled)
            try:
                os.rename(temporary, target)
            except FileExistsError:
                existing = _read_json(os.path.join(target, MANIFEST_NAME))
                if existing.get("sha256") != digest:
                    raise KnowledgeBaseError("source identity collision")
                self._verify_source_integrity(
                    project_id, source_id, existing, cancelled=cancelled)
                return {**existing, "deduplicated": True}
            _fsync_directory(sources_dir)
        finally:
            if _safe_directory(
                    temporary, "knowledge import staging directory",
                    missing_ok=True):
                try:
                    _remove_private_tree(temporary, cancelled=cancelled)
                except KnowledgeWorkCancelled:
                    # Hidden staging is never a published source. A later idle
                    # import/health pass resumes its cleanup.
                    pass
        if project is not None:
            refreshed = dict(project)
            refreshed["updated_at"] = imported_at
            _atomic_json(os.path.join(project_dir, PROJECT_NAME), refreshed)
        return {**manifest, "deduplicated": False}

    def _iter_projects(self, project_ids: Iterable[str] = (), *,
                       cancelled=None) -> Iterable[tuple[str, str]]:
        requested = [_project_id(item) for item in project_ids]
        if requested:
            for project_id in requested:
                _check_cancelled(cancelled)
                directory = self._project_dir(project_id)
                if self._project_metadata(project_id) is not None:
                    yield project_id, directory
            return
        if not _safe_directory(
                self.root, "knowledge root", missing_ok=True):
            return
        if not _safe_directory(
                self.projects_root, "knowledge projects directory",
                missing_ok=True):
            return
        for name in sorted(os.listdir(self.projects_root)):
            _check_cancelled(cancelled)
            directory = os.path.join(self.projects_root, name)
            metadata_path = os.path.join(directory, PROJECT_NAME)
            try:
                info = os.lstat(directory)
            except OSError as exc:
                raise KnowledgeBaseError(
                    f"cannot inspect knowledge project: {exc}") from exc
            if stat.S_ISLNK(info.st_mode):
                raise KnowledgeBaseError("knowledge project directory is unsafe")
            if not stat.S_ISDIR(info.st_mode):
                continue
            if not _regular_file_exists(
                    metadata_path, "knowledge project metadata",
                    missing_ok=True):
                continue
            metadata = _read_json(metadata_path)
            project_id = str(metadata.get("project_id") or "")
            if not project_id or name != _project_key(project_id):
                raise KnowledgeBaseError("project metadata identity mismatch")
            if self._project_metadata(project_id) is None:
                raise KnowledgeBaseError("knowledge project is incomplete")
            yield project_id, directory

    def list_sources(self, *, project_ids: Iterable[str] = (),
                     source_ids: Iterable[str] = (), all_projects: bool = False,
                     cancelled=None) -> list[dict]:
        projects = tuple(project_ids)
        selected = {_source_id(item) for item in source_ids}
        if not projects and not selected and not all_projects:
            raise KnowledgeScopeError(
                "listing knowledge sources requires project_ids, source_ids, or all_projects=true")
        manifests: list[dict] = []
        for project_id, project_dir in self._iter_projects(
                projects, cancelled=cancelled):
            _check_cancelled(cancelled)
            sources = os.path.join(project_dir, "sources")
            _safe_directory(sources, "knowledge sources directory")
            for name in sorted(os.listdir(sources)):
                _check_cancelled(cancelled)
                if selected and name not in selected:
                    continue
                directory = os.path.join(sources, name)
                try:
                    info = os.lstat(directory)
                except OSError as exc:
                    raise KnowledgeBaseError(
                        f"cannot inspect knowledge source: {exc}") from exc
                if stat.S_ISLNK(info.st_mode):
                    raise KnowledgeBaseError("knowledge source directory is unsafe")
                if not stat.S_ISDIR(info.st_mode) or not _SOURCE_ID_RE.fullmatch(name):
                    continue
                path = os.path.join(directory, MANIFEST_NAME)
                if not _regular_file_exists(
                        path, "knowledge source metadata", missing_ok=True):
                    continue
                manifest = _read_json(path)
                if (manifest.get("project_id") != project_id
                        or manifest.get("source_id") != name):
                    raise KnowledgeBaseError("source metadata identity mismatch")
                manifests.append(manifest)
        manifests.sort(key=lambda row: (str(row.get("project_id")),
                                        str(row.get("title")),
                                        str(row.get("source_id"))))
        return manifests

    def _verify_source_integrity(
            self, project_id: str, source_id: str, manifest: dict, *,
            cancelled=None,
    ) -> tuple[str, str]:
        """Revalidate the managed original and its derived citation text.

        Opening an imported Word/Excel/etc. file hands it to another desktop
        application, which may save a replacement in place.  Citations must
        never keep quoting the old extracted text while opening different
        bytes, so every retrieval/resolve/health boundary checks both digests
        and fails closed on a changed or unsafe path.
        """
        project_id = _project_id(project_id)
        source_id = _source_id(source_id)
        if (manifest.get("project_id") != project_id
                or manifest.get("source_id") != source_id):
            raise KnowledgeBaseError("source metadata identity mismatch")
        project_dir = self._project_dir(project_id)
        sources_dir = os.path.join(project_dir, "sources")
        directory = os.path.join(sources_dir, source_id)
        for managed, label in (
            (self.root, "knowledge root"),
            (self.projects_root, "knowledge projects directory"),
            (project_dir, "knowledge project directory"),
            (sources_dir, "knowledge sources directory"),
            (directory, "knowledge source directory"),
        ):
            _safe_directory(managed, label)

        relative = str(manifest.get("original_path") or "")
        if not relative or os.path.basename(relative) != relative:
            raise KnowledgeBaseError("managed source path is malformed")
        original_path = os.path.join(directory, relative)
        segments_path = os.path.join(directory, SEGMENTS_NAME)
        original_digest, original_size = _regular_file_digest(
            original_path, "managed source copy", cancelled=cancelled)
        expected_digest = str(manifest.get("sha256") or "")
        expected_size = manifest.get("size_bytes")
        if (original_digest != expected_digest
                or not isinstance(expected_size, int)
                or isinstance(expected_size, bool)
                or original_size != expected_size):
            raise KnowledgeBaseError(
                "managed source copy changed after import; remove and add it again")
        segments_digest, _ = _regular_file_digest(
            segments_path, "derived knowledge segments", cancelled=cancelled)
        if segments_digest != str(manifest.get("segments_sha256") or ""):
            raise KnowledgeBaseError(
                "derived knowledge segments failed their integrity check")
        # Backward-compatible: imports created before the local Markdown
        # projection existed have neither field and remain readable. New
        # imports bind the projection to the manifest like the JSON segments.
        markdown_relative = str(manifest.get("derived_markdown_path") or "")
        markdown_expected = str(manifest.get("derived_markdown_sha256") or "")
        if markdown_relative or markdown_expected:
            if markdown_relative != MARKDOWN_NAME or not markdown_expected:
                raise KnowledgeBaseError("derived Markdown metadata is malformed")
            markdown_path = os.path.join(directory, markdown_relative)
            markdown_digest, _ = _regular_file_digest(
                markdown_path, "derived knowledge Markdown", cancelled=cancelled)
            if markdown_digest != markdown_expected:
                raise KnowledgeBaseError(
                    "derived knowledge Markdown failed its integrity check")
        return original_path, segments_path

    def records(self, *, project_ids: Iterable[str] = (),
                source_ids: Iterable[str] = (), cancelled=None) -> list[dict]:
        projects = tuple(project_ids)
        selected = {_source_id(item) for item in source_ids}
        if not projects and not selected:
            raise KnowledgeScopeError(
                "knowledge retrieval requires explicit project_ids or source_ids")
        records: list[dict] = []
        manifests = self.list_sources(
            project_ids=projects, source_ids=selected,
            all_projects=bool(selected and not projects), cancelled=cancelled)
        for manifest in manifests:
            if callable(cancelled) and cancelled():
                raise KnowledgeWorkCancelled("knowledge work was cancelled")
            project_id = str(manifest.get("project_id") or "")
            source_id = _source_id(manifest.get("source_id"))
            _, path = self._verify_source_integrity(
                project_id, source_id, manifest, cancelled=cancelled)
            try:
                with open(path, encoding="utf-8") as handle:
                    for line in handle:
                        if callable(cancelled) and cancelled():
                            raise KnowledgeWorkCancelled(
                                "knowledge work was cancelled")
                        try:
                            segment = json.loads(line)
                        except ValueError:
                            continue
                        if not isinstance(segment, dict) or not str(segment.get("text") or "").strip():
                            continue
                        segment_id = str(segment.get("segment_id") or "")
                        records.append({
                            "id": segment_id,
                            "segment_id": segment_id,
                            "source_type": "document",
                            "source_id": source_id,
                            "source_title": str(manifest.get("title") or "document"),
                            "source_hash": str(manifest.get("sha256") or ""),
                            "project_id": project_id,
                            "text": str(segment.get("text") or ""),
                            "locator": dict(segment.get("locator") or {}),
                            "sort_ts": float(manifest.get("imported_at") or 0.0),
                        })
            except OSError as exc:
                raise KnowledgeBaseError(
                    f"cannot read derived segments for {source_id}: {exc}") from exc
        return records

    def delete_source(self, *, project_id: str, source_id: str,
                      cancelled=None) -> dict:
        _check_cancelled(cancelled)
        project_id = _project_id(project_id)
        source_id = _source_id(source_id)
        sources_dir = os.path.join(self._project_dir(project_id), "sources")
        target = os.path.join(sources_dir, source_id)
        if not self._ensure_project_layout(project_id, create=False):
            return {"source_id": source_id, "removed": False}
        if not _safe_directory(
                target, "knowledge source directory", missing_ok=True):
            return {"source_id": source_id, "removed": False}
        manifest = _read_json(os.path.join(target, MANIFEST_NAME))
        if manifest.get("project_id") != project_id or manifest.get("source_id") != source_id:
            raise KnowledgeBaseError("source metadata identity mismatch")
        # Removing a potentially large tree in place is not cancellable and
        # can expose a half-deleted canonical source.  Atomically retire it
        # from the source namespace first; any interrupted cleanup is merely
        # an ignored tombstone and never a partially published source.
        _check_cancelled(cancelled)
        tombstone = os.path.join(
            sources_dir, f".delete-{source_id}-{time.time_ns()}")
        os.rename(target, tombstone)
        _fsync_directory(sources_dir)
        # The namespace change is already committed. Cleanup checks the capture
        # token before every filesystem operation; if Record arrives, leave the
        # non-canonical tombstone for a later idle health/import pass.
        try:
            _remove_private_tree(tombstone, cancelled=cancelled)
        except KnowledgeWorkCancelled:
            pass
        return {"source_id": source_id, "removed": True}

    def source_path(self, *, project_id: str, source_id: str,
                    cancelled=None) -> str:
        """Resolve a managed original for an explicit, validated source."""
        _check_cancelled(cancelled)
        project_id = _project_id(project_id)
        source_id = _source_id(source_id)
        directory = os.path.join(
            self._project_dir(project_id), "sources", source_id)
        manifest = _read_json(os.path.join(directory, MANIFEST_NAME))
        path, _ = self._verify_source_integrity(
            project_id, source_id, manifest, cancelled=cancelled)
        return path

    def resolve_segment(self, *, project_id: str, source_id: str,
                        segment_id: str, cancelled=None) -> dict:
        """Resolve a citation from canonical metadata, never client locators."""
        _check_cancelled(cancelled)
        project_id = _project_id(project_id)
        source_id = _source_id(source_id)
        segment_id = str(segment_id or "").strip()
        if not segment_id:
            raise KnowledgeScopeError("resolving a citation requires segment_id")
        directory = os.path.join(
            self._project_dir(project_id), "sources", source_id)
        manifest = _read_json(os.path.join(directory, MANIFEST_NAME))
        _, segments_path = self._verify_source_integrity(
            project_id, source_id, manifest, cancelled=cancelled)
        try:
            with open(segments_path, encoding="utf-8") as handle:
                for line in handle:
                    _check_cancelled(cancelled)
                    try:
                        segment = json.loads(line)
                    except ValueError:
                        continue
                    if (isinstance(segment, dict)
                            and segment.get("segment_id") == segment_id):
                        return {
                            "project_id": project_id,
                            "source_id": source_id,
                            "source_title": str(manifest.get("title") or "document"),
                            "source_hash": str(manifest.get("sha256") or ""),
                            "segment_id": segment_id,
                            "locator": dict(segment.get("locator") or {}),
                            "text": str(segment.get("text") or ""),
                            "path": self.source_path(
                                project_id=project_id, source_id=source_id,
                                cancelled=cancelled),
                        }
        except OSError as exc:
            raise KnowledgeBaseError(f"cannot resolve source segment: {exc}") from exc
        raise KnowledgeScopeError("segment_id does not belong to the selected source")

    def health(self, *, cancelled=None) -> dict:
        for _, project_dir in self._iter_projects(cancelled=cancelled):
            _cleanup_hidden_source_work(
                os.path.join(project_dir, "sources"), cancelled=cancelled)
        parsers = {extension: "available" for extension in sorted(_TEXT_EXTENSIONS)}
        for extension, module in ((".docx", "docx"), (".xlsx", "openpyxl"),
                                  (".pptx", "pptx"), (".pdf", "pypdf")):
            try:
                __import__(module)
            except ImportError:
                parsers[extension] = "unavailable"
            else:
                parsers[extension] = "available"
        corrupt = 0
        sources = 0
        try:
            manifests = self.list_sources(
                all_projects=True, cancelled=cancelled)
            sources = len(manifests)
            for manifest in manifests:
                if callable(cancelled) and cancelled():
                    raise KnowledgeWorkCancelled("knowledge work was cancelled")
                try:
                    if manifest.get("status") != "ready":
                        raise KnowledgeBaseError("source is not ready")
                    self._verify_source_integrity(
                        str(manifest.get("project_id") or ""),
                        str(manifest.get("source_id") or ""), manifest,
                        cancelled=cancelled)
                except KnowledgeWorkCancelled:
                    raise
                except KnowledgeBaseError:
                    corrupt += 1
        except KnowledgeWorkCancelled:
            raise
        except KnowledgeBaseError:
            corrupt += 1
        return {
            "schema": KNOWLEDGE_SCHEMA_VERSION,
            "root": self.root,
            "sources": sources,
            "corrupt_sources": corrupt,
            "parsers": parsers,
            "ready": corrupt == 0,
            "network_required": False,
        }
