import "@fontsource/ibm-plex-sans/400.css";
import "@fontsource/ibm-plex-sans/500.css";
import "@fontsource/ibm-plex-sans/600.css";
import "@fontsource/ibm-plex-mono/400.css";
import "@fontsource/ibm-plex-mono/500.css";
import "@fontsource/newsreader/400.css";
import "@fontsource/newsreader/500.css";
import "./styles/app.css";

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { Layout } from "./components/layout";
import { CustomerPage } from "./pages/CustomerPage";
import { DecisionPage } from "./pages/DecisionPage";
import { ModelsPage } from "./pages/ModelsPage";
import { MonitoringPage } from "./pages/MonitoringPage";
import { PolicyPage } from "./pages/PolicyPage";
import { QueuePage } from "./pages/QueuePage";
import { ScorePage } from "./pages/ScorePage";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<QueuePage />} />
          <Route path="decisions/:id" element={<DecisionPage />} />
          <Route path="score" element={<ScorePage />} />
          <Route path="policy" element={<PolicyPage />} />
          <Route path="models" element={<ModelsPage />} />
          <Route path="monitoring" element={<MonitoringPage />} />
          <Route path="customer" element={<CustomerPage />} />
          <Route path="*" element={<div className="empty">Nothing at this address.</div>} />
        </Route>
      </Routes>
    </BrowserRouter>
  </StrictMode>,
);
