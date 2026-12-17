import React from "react";
import ReactDOM from "react-dom/client";
import { Drawer, MantineProvider, Modal, createTheme } from "@mantine/core";
import "@mantine/core/styles.css";
import "./theme.css";
import App from "./App";
import { useScheme } from "./board/look";
import "./labs"; // read the labs once, as the app starts
import { loadDefaults, loadSettings } from "./settings";
import { useApp } from "./store";

// On a phone, dialogs and drawers take the whole screen. Anywhere, a pinch
// zooms with one open: their scroll lock takes two fingers for a scroll
// and stops it otherwise, which left a phone zoomed in on a dialog (its
// close button off the screen) with no way out.
const phone = typeof window !== "undefined" && window.matchMedia("(max-width: 767px)").matches;
const pinch = { removeScrollProps: { allowPinchZoom: true } };
const theme = createTheme({
  primaryColor: "teal",
  components: phone
    ? {
        Modal: Modal.extend({ defaultProps: { ...pinch, fullScreen: true } }),
        Drawer: Drawer.extend({ defaultProps: { ...pinch, size: "100%", position: "bottom" } }),
      }
    : {
        Modal: Modal.extend({ defaultProps: pinch }),
        Drawer: Drawer.extend({ defaultProps: pinch }),
      },
});

// The app in its color mode (the look's menu's, or Woogles').
function Root() {
  return (
    <MantineProvider forceColorScheme={useScheme()} theme={theme}>
      <App />
    </MantineProvider>
  );
}

function render() {
  ReactDOM.createRoot(document.getElementById("root")!).render(
    <React.StrictMode>
      <Root />
    </React.StrictMode>,
  );
}

// The settings first, so the board is drawn in its look: the defaults,
// then the file's over them; without the file's, the defaults and why.
loadDefaults()
  .then((d) => {
    useApp.setState({ defaults: d });
    useApp.getState().applySettings(d);
    return loadSettings();
  })
  .then((s) => useApp.getState().applySettings(s))
  .catch((e) => useApp.setState({ error: "The settings couldn't be read: " + (e instanceof Error ? e.message : String(e)) }))
  .finally(render);
