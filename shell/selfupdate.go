package shell

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"github.com/domino14/macondo/installer"
)

// update is `update` (is there a newer release?), `update install` (get
// it, check it and install it) and `update restart` (start the installed
// version in place of this one).
func (sc *ShellController) update(cmd *shellcmd) (*Response, error) {
	layout, err := installer.DefaultLayout()
	if err != nil {
		return nil, err
	}
	verb := ""
	if len(cmd.args) > 0 {
		verb = cmd.args[0]
	}
	if verb == "restart" {
		if !layout.Installed() {
			return nil, errors.New("Macondo isn't installed for this user: nothing to restart into")
		}
		sc.closeEngine()
		return nil, installer.Restart(filepath.Join(layout.App, installer.Exe("macondo")))
	}
	if verb != "" && verb != "install" {
		return nil, fmt.Errorf("update takes install or restart, not %q", verb)
	}
	if !installer.IsRelease(sc.macondoVersion) {
		return nil, installer.ErrDevBuild
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Minute)
	defer cancel()
	c := installer.DefaultClient
	rel, err := c.LatestFor(ctx, sc.macondoVersion)
	if err != nil {
		return nil, fmt.Errorf("finding the latest release: %w", err)
	}
	newer, err := installer.Newer(rel.Tag, sc.macondoVersion)
	if err != nil {
		return nil, err
	}
	if !newer {
		return msg(fmt.Sprintf("You are running the latest release (%s).", sc.macondoVersion)), nil
	}
	if verb != "install" {
		return msg(fmt.Sprintf("Macondo %s is out (you have %s). Type `update install` to install it.", rel.Tag, sc.macondoVersion)), nil
	}
	sc.showMessage(fmt.Sprintf("Downloading Macondo %s ...", rel.Tag))
	lastShown := -1
	u, err := c.Fetch(ctx, rel, func(done, total int64) {
		if total > 0 {
			if pct := int(100 * done / total); pct/10 != lastShown/10 {
				lastShown = pct
				sc.showMessage(fmt.Sprintf("  %d%% of %.0f MB", pct, float64(total)/(1<<20)))
			}
		}
	})
	if err != nil {
		return nil, fmt.Errorf("downloading the update: %w", err)
	}
	defer u.Cleanup()
	var out strings.Builder
	err = u.Install(&out)
	sc.showMessage(out.String())
	if err != nil {
		return nil, err
	}
	return msg(fmt.Sprintf("Installed Macondo %s in %s. Type `update restart` to start it now, or start it yourself.",
		rel.Tag, layout.App)), nil
}
