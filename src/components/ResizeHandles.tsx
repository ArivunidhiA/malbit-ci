import { resizeWindowWithArrow, startResize } from "../lib/tauriWindow";
import { RESIZE_CURSORS, type ResizeDir } from "../lib/windowResize";
import { useAppStore, useSettingsStore } from "../stores/appStore";
import { uiMessage } from "../lib/uiLanguage";

interface HandleSpec {
  dir: ResizeDir;
  className: string;
}

// Edge + corner grips for a frameless window. Edges are thin strips; corners
// are small squares with higher z so they win at the intersections.
const HANDLES: HandleSpec[] = [
  { dir: "North", className: "top-0 left-2 right-2 h-1.5" },
  { dir: "South", className: "bottom-0 left-2 right-2 h-1.5" },
  { dir: "West", className: "left-0 top-2 bottom-2 w-1.5" },
  { dir: "East", className: "right-0 top-2 bottom-2 w-1.5" },
  { dir: "NorthWest", className: "top-0 left-0 w-3 h-3 z-10" },
  { dir: "NorthEast", className: "top-0 right-0 w-3 h-3 z-10" },
  { dir: "SouthWest", className: "bottom-0 left-0 w-3 h-3 z-10" },
  // The south-east grip is also the sole keyboard-accessible resize control,
  // so it meets the 24px operational target instead of exposing an invisible
  // 12px focus stop. The other seven grips remain pointer-only hit regions.
  { dir: "SouthEast", className: "bottom-0 right-0 w-6 h-6 z-10" },
];

export function ResizeHandles() {
  const language = useSettingsStore((s) => s.settings.uiLanguage);
  const isCollapsed = useAppStore((s) => s.isCollapsed);
  if (isCollapsed) return null;
  return (
    <>
      {HANDLES.map((h) => (
        <div
          key={h.dir}
          className={`no-drag absolute ${h.className}`}
          style={{ cursor: RESIZE_CURSORS[h.dir] }}
          data-tauri-drag-region="false"
          role={h.dir === "SouthEast" ? "button" : undefined}
          tabIndex={h.dir === "SouthEast" ? 0 : undefined}
          aria-hidden={h.dir === "SouthEast" ? undefined : true}
          aria-label={h.dir === "SouthEast"
            ? uiMessage(language, "window.resizeKeyboard")
            : undefined}
          onKeyDown={h.dir === "SouthEast" ? (event) => {
            if (!event.key.startsWith("Arrow")) return;
            event.preventDefault();
            void resizeWindowWithArrow(event.key);
          } : undefined}
          onMouseDown={(e) => {
            if (e.button !== 0) return;
            e.preventDefault();
            e.stopPropagation();
            void startResize(h.dir, e);
          }}
        />
      ))}
    </>
  );
}
