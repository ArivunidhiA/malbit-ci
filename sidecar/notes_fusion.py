"""Read shared user-note anchors without changing the authoritative note journal."""
from notes import NoteStore


def shared_note_anchors(session_dir: str) -> str:
    return '\n'.join(f'- {note.body.strip()}' for note in NoteStore(session_dir).state().values()
                     if not note.deleted and note.visibility == 'shared' and note.body.strip())
