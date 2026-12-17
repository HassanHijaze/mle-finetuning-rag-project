"""Split the policy files into chunks, one per paragraph."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict

# MiniLM cuts input at 256 tokens. A longer paragraph must fail instead of losing text silently.
MAX_PARAGRAPH_WORDS = 150


class Chunk(BaseModel):
    """One paragraph of a policy, with everything needed to cite it."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    title: str
    position: int
    text: str

    @property
    def chunk_id(self) -> str:
        return f"{self.doc_id}#{self.position}"

    @property
    def embedded_text(self) -> str:
        """The title gives short paragraphs their topic. The model only ever sees `text`."""
        return f"{self.title}: {self.text}"


def chunk_document(path: Path) -> list[Chunk]:
    """Split one Markdown file into paragraph chunks."""
    blocks = path.read_text(encoding="utf-8").replace("\r\n", "\n").strip().split("\n\n")
    heading, *paragraphs = [" ".join(block.split()) for block in blocks if block.strip()] or [""]
    if not heading.startswith("# "):
        raise ValueError(f"{path.name} must start with a '# ' heading followed by a blank line")
    for paragraph in paragraphs:
        if len(paragraph.split()) > MAX_PARAGRAPH_WORDS:
            raise ValueError(f"{path.name} has a paragraph of more than {MAX_PARAGRAPH_WORDS} words")
    title = heading.removeprefix("# ")
    return [
        Chunk(doc_id=path.stem, title=title, position=position, text=paragraph)
        for position, paragraph in enumerate(paragraphs)
    ]


def load_chunks(folder: Path) -> list[Chunk]:
    """Chunk every policy file, in file-name order."""
    chunks = [chunk for path in sorted(folder.glob("*.md")) for chunk in chunk_document(path)]
    if not chunks:
        raise ValueError(f"No policy text found in {folder}")
    return chunks
