package installer

import "syscall"

// readOnlyVolume says whether the file system p is on is mounted read
// only.
var readOnlyVolume = func(p string) bool {
	var st syscall.Statfs_t
	if err := syscall.Statfs(p, &st); err != nil {
		return false
	}
	return st.Flags&0x1 != 0 // MNT_RDONLY
}
