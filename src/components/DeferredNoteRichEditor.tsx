import { useEffect, useState, type ComponentProps } from "react";
import type { NoteRichEditor } from "./NoteRichEditor";

type Props = ComponentProps<typeof NoteRichEditor>;
type EditorComponent = typeof NoteRichEditor;
let loadedEditor: EditorComponent | undefined;

/** Keep the panel's draft/save lifecycle alive while its local editor loads. */
export function DeferredNoteRichEditor(props: Props) {
  const [Editor, setEditor] = useState<EditorComponent | undefined>(() => loadedEditor);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    if (Editor) return;
    let active = true;
    import("./NoteRichEditor").then((module) => {
      loadedEditor = module.NoteRichEditor;
      if (active) setEditor(() => module.NoteRichEditor);
    }).catch(() => { if (active) setFailed(true); });
    return () => { active = false; };
  }, [Editor, attempt]);

  if (Editor) return <Editor {...props} />;
  return <div className="rounded bg-white/5 px-2 py-1.5 text-xs text-white/70">
    <p role={failed ? "alert" : "status"} aria-live="polite">
      {failed
        ? props.t("Editor unavailable", "편집기를 사용할 수 없음")
        : props.t("Loading note editor…", "메모 편집기 불러오는 중…")}
    </p>
    {failed && <button type="button" className="mt-2 rounded px-2 py-1 hover:bg-white/10"
      onClick={() => { setFailed(false); setAttempt((value) => value + 1); }}>
      {props.t("Retry note editor", "메모 편집기 다시 시도")}
    </button>}
    {props.state.value && <div role="region" aria-label={props.t("Retained note preview", "유지된 메모 미리보기")}
      className="mt-2 whitespace-pre-wrap break-words text-white/90">{props.state.value}</div>}
  </div>;
}
