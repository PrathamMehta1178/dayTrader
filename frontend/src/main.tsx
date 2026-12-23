import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router";
import App from "./App";
import { LiveProvider } from "./api/live";
import AuthGate from "./auth/AuthGate";
import "./styles.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <BrowserRouter>
      <AuthGate>
        <LiveProvider>
          <App />
        </LiveProvider>
      </AuthGate>
    </BrowserRouter>
  </StrictMode>,
);
