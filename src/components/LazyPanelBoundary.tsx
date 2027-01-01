import { Component, Suspense, useLayoutEffect, useRef, type ErrorInfo, type MutableRefObject, type ReactNode } from "react";
import { useRetainThroughExit } from "./PanelTransition";

interface LazyPanelBoundaryProps {
  label: string;
  onDismiss: () => void;
  children: ReactNode;
  active?: boolean;
  exitDurationMs?: number;
  errorText?: string;
  closeText?: string;
}

interface LazyPanelErrorState {
  failed: boolean;
}

class LazyPanelErrorBoundary extends Component<
  LazyPanelBoundaryProps,
  LazyPanelErrorState
> {
  state: LazyPanelErrorState = { failed: false };

  static getDerivedStateFromError(): LazyPanelErrorState {
    return { failed: true };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error(`[hud] ${this.props.label} chunk failed to load`, error, info);
  }

  render(): ReactNode {
    if (this.state.failed) {
      if (this.props.active === false) return null;
      return (
        <div
          role="alert"
          className="no-drag absolute inset-x-3 top-14 z-30 rounded-xl border border-accent-alert/40 bg-black p-4 text-sm text-white/85 shadow-2xl"
        >
          <p>{this.props.errorText ?? `Can’t open ${this.props.label}`}</p>
          <button
            type="button"
            className="glass-button mt-3 px-3 py-1.5"
            onClick={this.props.onDismiss}
          >
            {this.props.closeText ?? "Close"}
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

function PanelContent({
  children,
  committed,
}: {
  children: ReactNode;
  committed: MutableRefObject<boolean>;
}) {
  useLayoutEffect(() => {
    committed.current = true;
    return () => { committed.current = false; };
  }, [committed]);
  return children;
}

/** Accessible loading/error shell for panels delivered as optional chunks. */
export function LazyPanelBoundary({
  label,
  onDismiss,
  children,
  active = true,
  exitDurationMs,
  errorText,
  closeText,
}: LazyPanelBoundaryProps) {
  const committed = useRef(false);
  const showExit = !active && committed.current;
  const retained = useRetainThroughExit(active, showExit ? exitDurationMs : 0);
  if (!retained || (!active && !showExit)) return null;
  return (
    <LazyPanelErrorBoundary
      label={label}
      onDismiss={onDismiss}
      active={active}
      errorText={errorText}
      closeText={closeText}
    >
      <Suspense fallback={null}>
        <PanelContent committed={committed}>{children}</PanelContent>
      </Suspense>
    </LazyPanelErrorBoundary>
  );
}
