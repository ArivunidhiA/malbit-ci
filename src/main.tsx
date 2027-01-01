import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import { emit } from "@tauri-apps/api/event";
import { afterPaint } from "./bootDiagnostics";
import "./styles/globals.css";

function BootPaintObservation() {
  React.useEffect(() => afterPaint(() => {
    void emit("malbit:window-rendered").catch(() => {
      // Browser-only development has no native diagnostic listener.
    });
  }), []);
  return null;
}

ReactDOM.createRoot(document.getElementById("root") as HTMLElement).render(
  <React.StrictMode>
    <App />
    <BootPaintObservation />
  </React.StrictMode>
);
