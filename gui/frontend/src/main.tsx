import React from "react";
import ReactDOM from "react-dom/client";
import { MantineProvider } from "@mantine/core";
import "@mantine/core/styles.css";
import App from "./App";
import { loadSettings } from "./settings";
import { useApp } from "./store";

function render() {
  ReactDOM.createRoot(document.getElementById("root")!).render(
    <React.StrictMode>
      <MantineProvider defaultColorScheme="dark" theme={{ primaryColor: "teal" }}>
        <App />
      </MantineProvider>
    </React.StrictMode>,
  );
}

// The settings first, so the board is drawn in its look; without them,
// the defaults and why.
loadSettings()
  .then((s) => useApp.getState().applySettings(s))
  .catch((e) => useApp.setState({ error: "The settings couldn't be read: " + (e instanceof Error ? e.message : String(e)) }))
  .finally(render);
