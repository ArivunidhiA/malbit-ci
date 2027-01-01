import { useEffect, useRef, useState } from "react";
import { EditorContent, useEditor } from "@tiptap/react";
import Document from "@tiptap/extension-document";
import Paragraph from "@tiptap/extension-paragraph";
import Text from "@tiptap/extension-text";
import HardBreak from "@tiptap/extension-hard-break";
import Bold from "@tiptap/extension-bold";
import Italic from "@tiptap/extension-italic";
import Strike from "@tiptap/extension-strike";
import Code from "@tiptap/extension-code";
import { UndoRedo } from "@tiptap/extensions";
import type { Editor } from "@tiptap/core";
import type { EditorState } from "../lib/noteEditor";
import { literalNote, richNoteText, type RichNote } from "../lib/richNote";

export const noteExtensions = () => [Document, Paragraph, Text, HardBreak, Bold, Italic, Strike, Code, UndoRedo];

interface Props {
  state: EditorState;
  enabled: boolean;
  label: string;
  onInput: (body: string, rich: RichNote) => void;
  onCompositionStart: () => void;
  onCompositionEnd: (body: string, rich?: RichNote) => void;
  onBlur: () => void;
  t: (english: string, korean: string) => string;
}

/** Own one ProseMirror instance for the loaded document. Acks and live store
 * updates never replace its content, selection, history, or IME DOM. */
export function NoteRichEditor(props: Props) {
  const callbacks = useRef(props);
  callbacks.current = props;
  const [error, setError] = useState<string | null>(null);
  const [interruptedComposition, setInterruptedComposition] = useState(props.state.composing);
  const publish = (editor: Editor, compositionEnd = false) => {
    const rich: RichNote = { version: 1, doc: editor.getJSON() };
    try {
      const body = richNoteText(rich);
      setError(null);
      if (compositionEnd) callbacks.current.onCompositionEnd(body, rich);
      else callbacks.current.onInput(body, rich);
    } catch {
      const body = editor.getText({ blockSeparator: "\n" });
      if (compositionEnd) callbacks.current.onCompositionEnd(body, rich);
      else callbacks.current.onInput(body, rich);
      setError(callbacks.current.t("Note too large — shorten it", "메모가 너무 큼 — 줄여 주세요"));
    }
  };
  const editor = useEditor({
    extensions: noteExtensions(),
    content: props.state.richValue?.doc ?? literalNote(props.state.value).doc,
    enableInputRules: false,
    enablePasteRules: false,
    injectCSS: false,
    shouldRerenderOnTransaction: true,
    editable: props.enabled,
    editorProps: {
      attributes: {
        role: "textbox", "aria-label": props.label, "aria-multiline": "true",
        class: "min-h-24 whitespace-pre-wrap break-words px-2 py-1.5 text-xs text-white/90 outline-none [&_p]:m-0 [&_p]:min-h-[1em] [&_code]:font-mono [&_s]:line-through",
      },
      handleDOMEvents: {
        // PM's handlePaste/handleDrop run AFTER clipboard HTML parsing, and
        // handlePaste is skipped during composition. Intercept the DOM event
        // first so neither path can parse remote-resource HTML or insert it
        // through the browser's native default action.
        paste: (view, event) => {
          event.preventDefault();
          const text = event.clipboardData?.getData("text/plain");
          if (!text) return true;
          const doc = view.state.schema.nodeFromJSON(literalNote(text).doc);
          view.dispatch(view.state.tr.replaceSelection(doc.slice(0, doc.content.size)));
          return true;
        },
        drop: (_view, event) => { event.preventDefault(); return true; },
        compositionstart: () => { setInterruptedComposition(false); callbacks.current.onCompositionStart(); return false; },
        compositionend: () => {
          // ProseMirror applies the final DOM composition after this event.
          // Keep the store fence closed until that transaction has settled.
          queueMicrotask(() => queueMicrotask(() => { if (editor && !editor.isDestroyed) publish(editor, true); }));
          return false;
        },
      },
    },
    onUpdate: ({ editor }) => publish(editor),
    onBlur: () => callbacks.current.onBlur(),
  }, []);
  useEffect(() => { editor?.setEditable(props.enabled, false); }, [editor, props.enabled]);

  return <div className="rounded bg-white/5 focus-within:ring-1 focus-within:ring-white/20">
    <div role="group" aria-label={props.t("Note formatting", "메모 서식")} className="flex flex-wrap gap-1 border-b border-white/10 px-1 py-1">
      {([ ["bold", "Bold", "굵게"], ["italic", "Italic", "기울임"], ["strike", "Strike", "취소선"], ["code", "Code", "코드"] ] as const).map(([mark, english, korean]) =>
        <button key={mark} type="button" aria-pressed={editor?.isActive(mark) ?? false}
          disabled={!props.enabled || props.state.composing}
          onMouseDown={(event) => event.preventDefault()}
          onClick={() => editor?.chain().focus().toggleMark(mark).run()}
          className="rounded px-2 py-1 text-[11px] text-white/80 hover:bg-white/10 aria-pressed:bg-white/15 disabled:opacity-40">
          {props.t(english, korean)}
        </button>)}
      <button type="button" disabled={!props.enabled || props.state.composing || !editor?.can().undo()}
        onMouseDown={(event) => event.preventDefault()} onClick={() => editor?.chain().focus().undo().run()}
        className="px-2 text-[11px] text-white/80 disabled:opacity-40">{props.t("Undo", "실행 취소")}</button>
      <button type="button" disabled={!props.enabled || props.state.composing || !editor?.can().redo()}
        onMouseDown={(event) => event.preventDefault()} onClick={() => editor?.chain().focus().redo().run()}
        className="px-2 text-[11px] text-white/80 disabled:opacity-40">{props.t("Redo", "다시 실행")}</button>
    </div>
    <EditorContent editor={editor} />
    {editor && interruptedComposition && props.state.composing && !editor.view.composing && <div className="px-2 py-1 text-xs text-white/70">
      <p role="status">{props.t("Typing interrupted — review", "입력이 중단됨 — 확인하세요")}</p>
      <button type="button" className="mt-1 rounded px-2 py-1 text-xs text-white/80 hover:bg-white/10"
        onMouseDown={(event) => event.preventDefault()}
        onClick={() => {
          if (!editor.view.composing) {
            setInterruptedComposition(false);
            callbacks.current.onCompositionEnd(callbacks.current.state.value, callbacks.current.state.richValue);
          }
        }}>
        {props.t("Confirm retained text", "유지된 텍스트 확정")}
      </button>
    </div>}
    {error && <p role="alert" className="px-2 py-1 text-xs text-accent-alert">{error}</p>}
  </div>;
}
