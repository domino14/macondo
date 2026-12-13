//go:build js

package main

import "errors"

// In the browser the app is the page: nothing to install or update.

type updater struct{}

var errNoUpdates = errors.New("the analysis board updates with the site")

func (s *GameService) UpdateStatus() UpdateStatus { return UpdateStatus{Version: GitVersion} }

func (s *GameService) CheckUpdate() (UpdateStatus, error) { return s.UpdateStatus(), nil }

func (s *GameService) InstallHere() error { return errNoUpdates }

func (s *GameService) Update() error { return errNoUpdates }

func (s *GameService) RestartApp() error { return errNoUpdates }
