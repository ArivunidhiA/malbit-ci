import { useRef, useState } from "react";
import type { TranscriptChunk, UiLanguage } from "../types";
import { copyToClipboard } from "../lib/clipboard";
import { exportTranscript } from "../lib/services";
import { formatTranscriptTxt, formatTranscriptSrt, makeExportName } from "../lib/transcriptExport";
import { uiText } from "../lib/uiLanguage";
import { OverflowMenu, type OverflowItem } from "./OverflowMenu";

export interface TranscriptActionsProps {
  copyChunks: TranscriptChunk[];
  exportChunks: TranscriptChunk[];
  filtering: boolean;
  language: UiLanguage;
  sessionId: string;
  /** The source-text switch lives in the same menu as Copy and Export. */
  sourceTextVisible: boolean;
  onToggleSource: () => void;
}

// Loaded with its formatters before any copy control is enabled. No await
// separates a fresh click from the existing clipboard API/legacy fallback.
export function TranscriptActions({ copyChunks, exportChunks, filtering, language,
  sessionId, sourceTextVisible, onToggleSource }: TranscriptActionsProps) {
  const [pending, setPending] = useState<{ content: string; count: number } | null>(null);
  const [saving, setSaving] = useState(false);
  const saveInFlight = useRef(false);
  const [copyingExport, setCopyingExport] = useState(false);
  const copyExportInFlight = useRef(false);
  const t = (en: string, ko: string) => uiText(language, en, ko);
  const copyLabel = filtering ? t("Copy matches", "결과 복사") : t("Copy", "복사");
  const copy = async () => {
    await copyToClipboard(formatTranscriptTxt(copyChunks, { header: false, readerLang: language }));
  };
  const save = async (kind: "txt" | "srt") => {
    if (saveInFlight.current) return;
    const content = kind === "txt" ? formatTranscriptTxt(exportChunks, { readerLang: language })
      : formatTranscriptSrt(exportChunks, language);
    const count = exportChunks.length;
    saveInFlight.current = true;
    setPending(null);
    setSaving(true);
    try {
      const path = await exportTranscript(content, makeExportName(kind), sessionId);
      if (!path) setPending({ content, count });
    } catch {
      setPending({ content, count });
    } finally {
      saveInFlight.current = false;
      setSaving(false);
    }
  };
  const copyExport = async () => {
    if (!pending || copyExportInFlight.current) return;
    copyExportInFlight.current = true;
    setCopyingExport(true);
    try {
      const ok = await copyToClipboard(pending.content);
      if (ok) setPending((current) => current === pending ? null : current);
    } finally {
      copyExportInFlight.current = false;
      setCopyingExport(false);
    }
  };
  const items: OverflowItem[] = [
    {
      key: "source", role: "menuitemradio", checked: sourceTextVisible, disabled: filtering,
      label: t("Source text", "원문"), onSelect: onToggleSource,
    },
    { key: "copy", label: copyLabel, onSelect: () => { void copy(); } },
    {
      key: "txt", label: t("Export .txt", ".txt 내보내기"), disabled: saving,
      onSelect: () => { void save("txt"); },
    },
    {
      key: "srt", label: t("Export .srt", ".srt 내보내기"), disabled: saving,
      onSelect: () => { void save("srt"); },
    },
  ];
  return <>
    <OverflowMenu label={t("Options", "옵션")} placement="down" items={items} />
    {pending && <span className="flex items-center gap-1 text-xs text-white/70" role="status">
      {t("Export failed", "내보내기 실패")}
      <button type="button" onClick={copyExport} disabled={copyingExport} className="icon-button px-2">
        {t("Copy", "복사")}
      </button>
    </span>}
  </>;
}
