package main

// UpdateStatus is where the app stands: its version, whether it is a
// release run from where it was unpacked (CanInstall: then it offers to
// install itself), what is installed, and a newer release if one was
// found.
type UpdateStatus struct {
	Version    string `json:"version"`
	Release    bool   `json:"release"`
	CanInstall bool   `json:"canInstall"`
	// Installed is the installed version ("" if none, or unknown) and
	// InstallDir where it goes.
	Installed  string `json:"installed"`
	InstallDir string `json:"installDir"`
	// Latest is a newer release's tag, "" when there is none (or it
	// wasn't looked for).
	Latest string `json:"latest"`
	// From is, on macOS, where the app runs from when it offers to add
	// itself to Applications: "disk image" or "download" (macOS's
	// temporary copy of a download that wasn't moved). Elsewhere "".
	From string `json:"from"`
}

// UpdateProgress is a download's or an install's progress: the bytes so
// far and in all (-1 unknown), and once it is done, whether it went well.
type UpdateProgress struct {
	Tag   string `json:"tag"`
	Done  int64  `json:"done"`
	Total int64  `json:"total"`
	// Stage: "download", "install", "ready" (installed: restart into it)
	// or "failed" (Error says why).
	Stage string `json:"stage"`
	Error string `json:"error"`
}
