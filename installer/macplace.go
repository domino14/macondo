package installer

import "strings"

// Where a macOS app runs from that it shouldn't stay: an app there
// vanishes when the disk image is ejected, or runs from a new temporary
// copy each time.
const (
	// FromDiskImage: a read-only volume, as a mounted disk image is.
	FromDiskImage = "disk image"
	// FromDownload: macOS's temporary, read-only copy of a downloaded
	// app that hasn't been moved from where it was downloaded (App
	// Translocation).
	FromDownload = "download"
)

// MacPlace says whether a macOS app's program, exe, runs from the disk
// image (FromDiskImage) or from where it was downloaded (FromDownload):
// then the app offers to add itself to Applications. "" anywhere else: an
// app the user put somewhere on purpose stays there unasked.
func MacPlace(exe string) string {
	switch {
	case strings.Contains(exe, "/AppTranslocation/"):
		return FromDownload
	case strings.HasPrefix(exe, "/Volumes/") && readOnlyVolume(exe):
		return FromDiskImage
	}
	return ""
}
