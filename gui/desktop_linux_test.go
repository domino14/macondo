//go:build !server

package main

import (
	"testing"

	"github.com/matryer/is"
)

// Whether the environment the program started with sets the DMA-BUF
// switch: only an entry of that very name does.
func TestSetIn(t *testing.T) {
	is := is.New(t)
	env := []byte("HOME=/home/a\x00WEBKIT_DISABLE_DMABUF_RENDERER=1\x00PATH=/bin\x00")
	is.True(setIn(env, dmabufKey))
	is.True(setIn([]byte("WEBKIT_DISABLE_DMABUF_RENDERER=\x00"), dmabufKey)) // set, if empty
	is.True(!setIn([]byte("HOME=/home/a\x00XWEBKIT_DISABLE_DMABUF_RENDERER=1\x00"), dmabufKey))
	is.True(!setIn([]byte("A=WEBKIT_DISABLE_DMABUF_RENDERER=1\x00"), dmabufKey))
	is.True(!setIn(nil, dmabufKey))
}
