// Dragging any quiet part of the HUD moves the window (the HUD root is a
// "deep" Tauri drag region). Tauri's own walker already skips buttons, inputs
// and links; this guard covers what it cannot see.

const POPUP = '[role="menu"],[role="listbox"],.no-drag';

function isUserSelectNone(el: Element): boolean {
  const style = getComputedStyle(el) as CSSStyleDeclaration & { webkitUserSelect?: string };
  return style.userSelect === "none" || style.webkitUserSelect === "none";
}

function hasOwnText(el: Element): boolean {
  return Array.from(el.childNodes).some((n) => n.nodeType === Node.TEXT_NODE && Boolean(n.textContent?.trim()));
}

function onScrollbar(el: Element, event: MouseEvent): boolean {
  const html = el as HTMLElement;
  if (typeof html.getBoundingClientRect !== "function") return false;
  const r = html.getBoundingClientRect();
  const vertical = html.offsetWidth > html.clientWidth + 1
    && event.clientX >= r.left + html.clientLeft + html.clientWidth;
  const horizontal = html.offsetHeight > html.clientHeight + 1
    && event.clientY >= r.top + html.clientTop + html.clientHeight;
  return vertical || horizontal;
}

/** True when a mousedown must NOT start a window drag. */
export function blocksWindowDrag(event: MouseEvent): boolean {
  const target = event.target;
  if (!(target instanceof Element)) return false;
  if (target.closest(POPUP)) return true;
  if (onScrollbar(target, event)) return true;
  if (isUserSelectNone(target)) return false;
  return Boolean(target.closest(".select-text")) || hasOwnText(target);
}

/** Capture-phase guard: marks a protected target "false" for Tauri's handler. */
export function installWindowDragGuard(): () => void {
  const onDown = (event: MouseEvent) => {
    if (event.button !== 0 || !blocksWindowDrag(event)) return;
    const el = event.target as Element;
    const previous = el.getAttribute("data-tauri-drag-region");
    el.setAttribute("data-tauri-drag-region", "false");
    setTimeout(() => {
      if (previous === null) el.removeAttribute("data-tauri-drag-region");
      else el.setAttribute("data-tauri-drag-region", previous);
    }, 0);
  };
  window.addEventListener("mousedown", onDown, true);
  return () => window.removeEventListener("mousedown", onDown, true);
}
