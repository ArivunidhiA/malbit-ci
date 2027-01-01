import { useEffect, useRef } from "react";

/**
 * Modal semantics for a takeover overlay: role, focus, and escape.
 *
 * 2026-08-06 [omitted] (X-5). The wrap-up and the onboarding checklist are
 * full-surface takeovers with no `role="dialog"`, no initial focus, no focus
 * trap and no focus restoration — so Tab walked straight into the transcript
 * behind them, a screen reader announced nothing, and after Stop the keyboard
 * focus was wherever it happened to be rather than on the overlay's own
 * primary action. Those are the first three things an accessibility review
 * flags, and the sighted-keyboard cost is just as real.
 *
 * Returns a ref to put on the overlay's container. Give the container
 * `role="dialog" aria-modal="true"` and point `aria-labelledby` at its
 * heading; this hook owns the behaviour, not the markup.
 */
export function useDialog(open: boolean, onDismiss?: () => void) {
  const ref = useRef<HTMLDivElement>(null);
  const dismissRef = useRef(onDismiss);
  dismissRef.current = onDismiss;

  useEffect(() => {
    if (!open) return;
    const container = ref.current;
    if (!container) return;

    // Restore focus to whatever had it, so dismissing a takeover puts the user
    // back where they were rather than at the top of the document.
    const previous = document.activeElement as HTMLElement | null;

    const focusable = () =>
      Array.from(
        container.querySelectorAll<HTMLElement>(
          'button:not([disabled]), [href]:not([tabindex="-1"]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), summary, [tabindex]:not([tabindex="-1"])',
        ),
      ).filter((el) =>
        el.offsetParent !== null
        && !el.hasAttribute("disabled")
        && el.getAttribute("aria-disabled") !== "true"
      );

    // DOM order is the keyboard order, so the first enabled control is the
    // least surprising starting point. Destructive confirmations can mark a
    // safer choice explicitly without rearranging their visual/button order.
    const initial = focusable();
    const preferred = initial.find((element) =>
      element.hasAttribute("data-dialog-initial-focus")
    );
    (preferred ?? initial[0] ?? container).focus?.();

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        dismissRef.current?.();
        return;
      }
      if (event.key !== "Tab") return;
      const items = focusable();
      if (items.length === 0) {
        event.preventDefault();
        container.focus();
        return;
      }
      const first = items[0];
      const last = items[items.length - 1];
      const active = document.activeElement;
      // Wrap at both ends. Without this, Tab leaves the takeover and lands on
      // the content it is covering — which the user cannot see.
      if (!container.contains(active)) {
        event.preventDefault();
        (event.shiftKey ? last : first).focus();
      } else if (event.shiftKey && active === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && active === last) {
        event.preventDefault();
        first.focus();
      }
    };

    document.addEventListener("keydown", onKeyDown, true);
    return () => {
      document.removeEventListener("keydown", onKeyDown, true);
      previous?.focus?.();
    };
  }, [open]);

  return ref;
}
