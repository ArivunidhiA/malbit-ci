import { useEffect, useRef, useState } from "react";
import { MoreHorizontal } from "lucide-react";
import { PanelTransition } from "./PanelTransition";

export interface OverflowItem {
  key: string;
  label: string;
  onSelect: () => void;
  /** `menuitemradio` items need `checked`. */
  role?: "menuitem" | "menuitemradio";
  checked?: boolean;
  disabled?: boolean;
  /** Items sharing a `group` render together under that accessible name. */
  group?: string;
  /** Stable hook for the end-to-end harness. */
  e2e?: string;
}

interface Props {
  /** Accessible name of the trigger and of the menu. */
  label: string;
  items: OverflowItem[];
  placement: "up" | "down";
  className?: string;
  /** Lets a host whose window is short make room while the menu is open. */
  onOpenChange?: (open: boolean) => void;
}

/**
 * One quiet "…" control that holds the secondary actions of a bar. A real
 * menu: Enter/Space/ArrowDown on the trigger opens it, arrows/Home/End move,
 * Escape or an outside press closes it, and focus returns to the trigger.
 */
export function OverflowMenu({ label, items, placement, className = "", onOpenChange }: Props) {
  const [open, setOpen] = useState(false);
  useEffect(() => {
    onOpenChange?.(open);
    return () => onOpenChange?.(false);
  }, [open, onOpenChange]);
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const focusAfterOpen = useRef<"first" | "last">("first");

  const enabled = () => Array.from(
    menuRef.current?.querySelectorAll<HTMLButtonElement>("button:not(:disabled)") ?? [],
  );

  useEffect(() => {
    if (!open) return;
    const list = enabled();
    (focusAfterOpen.current === "last" ? list[list.length - 1] : list[0])?.focus();
    const onPointerDown = (event: MouseEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", onPointerDown);
    return () => document.removeEventListener("mousedown", onPointerDown);
  }, [open]);

  const close = (returnFocus: boolean) => {
    setOpen(false);
    if (returnFocus) triggerRef.current?.focus();
  };

  const onMenuKeyDown = (event: React.KeyboardEvent) => {
    const list = enabled();
    const index = list.indexOf(document.activeElement as HTMLButtonElement);
    const move = (to: number) => { event.preventDefault(); list[(to + list.length) % list.length]?.focus(); };
    switch (event.key) {
      case "ArrowDown": move(index + 1); break;
      case "ArrowUp": move(index < 0 ? -1 : index - 1); break;
      case "Home": move(0); break;
      case "End": move(-1); break;
      case "Escape":
        event.preventDefault();
        event.stopPropagation();
        close(true);
        break;
      case "Tab": close(false); break;
    }
  };

  const groups: Array<{ name?: string; items: OverflowItem[] }> = [];
  for (const item of items) {
    const last = groups[groups.length - 1];
    if (last && last.name === item.group) last.items.push(item);
    else groups.push({ name: item.group, items: [item] });
  }

  const origin = placement === "up" ? "bottom right" : "top right";
  return (
    <div ref={rootRef} className={`no-drag relative shrink-0 ${className}`}>
      <button
        ref={triggerRef}
        type="button"
        title={label}
        aria-label={label}
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={() => { focusAfterOpen.current = "first"; setOpen((value) => !value); }}
        onKeyDown={(event) => {
          if (event.key === "ArrowDown" || event.key === "ArrowUp") {
            event.preventDefault();
            focusAfterOpen.current = event.key === "ArrowUp" ? "last" : "first";
            setOpen(true);
          }
        }}
        className="icon-button text-white/50 transition-colors hover:text-white/85 aria-expanded:text-white/85"
      >
        <MoreHorizontal size={15} aria-hidden />
      </button>
      <PanelTransition motion="scale">
        {open && (
          <div
            key="menu"
            ref={menuRef}
            role="menu"
            aria-label={label}
            onKeyDown={onMenuKeyDown}
            style={{ transformOrigin: origin }}
            className={`absolute right-0 z-40 min-w-[11rem] rounded-xl border border-white/12 bg-black p-1 text-xs shadow-lg shadow-black/50 ${
              placement === "up" ? "bottom-full mb-2" : "top-full mt-2"
            }`}
          >
            {groups.map((group, groupIndex) => {
              const entries = group.items.map((item) => (
                <button
                  key={item.key}
                  type="button"
                  role={item.role ?? "menuitem"}
                  aria-checked={item.role === "menuitemradio" ? Boolean(item.checked) : undefined}
                  data-malbit-e2e={item.e2e}
                  disabled={item.disabled}
                  tabIndex={-1}
                  onClick={() => { close(true); item.onSelect(); }}
                  className="flex w-full items-center justify-between gap-3 rounded-lg px-3 py-2 text-left text-white/80 hover:bg-white/10 hover:text-white focus-visible:bg-white/10 disabled:cursor-not-allowed disabled:text-white/35"
                >
                  <span>{item.label}</span>
                  {item.role === "menuitemradio" && item.checked && <span aria-hidden>✓</span>}
                </button>
              ));
              return (
                <div key={group.name ?? `g${groupIndex}`} role={group.name ? "group" : undefined}
                  aria-label={group.name}
                  className={groupIndex > 0 ? "mt-1 border-t border-white/10 pt-1" : undefined}>
                  {group.name && <div aria-hidden className="type-label px-3 pb-1 pt-1">{group.name}</div>}
                  {entries}
                </div>
              );
            })}
          </div>
        )}
      </PanelTransition>
    </div>
  );
}
