// Labs (gui/labs.go): features still being built, merged a part at a time
// but off unless the labs setting names them (config.yaml's labs, or
// MACONDO_LABS). A feature's unfinished UI shows only while useLabs says
// it's on. Read once, as the app starts; the page (the web build) has
// none.
import { create } from "zustand";
import { GameService } from "../bindings/github.com/domino14/macondo/gui";
import type { Labs } from "../bindings/github.com/domino14/macondo/gui/models";
import { isWeb } from "./phone";

export const useLabs = create<Labs>(() => ({ play: false }));

if (!isWeb) {
  GameService.Labs()
    .then((l) => useLabs.setState(l))
    .catch(() => {});
}
