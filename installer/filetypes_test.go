package installer

import (
	"slices"
	"strings"
	"testing"

	"github.com/matryer/is"
)

// The app opens GCG and CGP files: each a type of the app's, listed among
// those that open the extension, and the extension's default only where
// no other app has it.
func TestFileTypeCommands(t *testing.T) {
	is := is.New(t)
	exe := `C:\Users\a b\AppData\Local\Programs\Macondo\macondo-gui.exe`
	cmds := fileTypeCommands(exe, func(ext, _ string) bool { return ext == ".gcg" })
	joined := make([]string, len(cmds))
	for i, c := range cmds {
		joined[i] = strings.Join(c, "|")
	}
	is.True(slices.Contains(joined, `add|HKCU\Software\Classes\Macondo.gcg\shell\open\command|/ve|/d|"`+exe+`" "%1"|/f`))
	is.True(slices.Contains(joined, `add|HKCU\Software\Classes\Macondo.gcg\DefaultIcon|/ve|/d|"`+exe+`",0|/f`))
	is.True(slices.Contains(joined, `add|HKCU\Software\Classes\.gcg\OpenWithProgids|/v|Macondo.gcg|/t|REG_NONE|/f`))
	is.True(slices.Contains(joined, `add|HKCU\Software\Classes\.cgp\OpenWithProgids|/v|Macondo.cgp|/t|REG_NONE|/f`))
	// .gcg's default free: taken; .cgp's another app's: left.
	is.True(slices.Contains(joined, `add|HKCU\Software\Classes\.gcg|/ve|/d|Macondo.gcg|/f`))
	is.True(!slices.Contains(joined, `add|HKCU\Software\Classes\.cgp|/ve|/d|Macondo.cgp|/f`))
}
