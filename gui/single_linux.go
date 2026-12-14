//go:build linux && !js

package main

import "github.com/godbus/dbus/v5"

// lockable: the session bus, which holds Linux's single-instance lock,
// answers. A private connection, closed after: Wails makes its own.
func lockable() bool {
	conn, err := dbus.SessionBusPrivateNoAutoStartup()
	if err != nil {
		return false
	}
	defer conn.Close()
	return conn.Auth(nil) == nil && conn.Hello() == nil
}
