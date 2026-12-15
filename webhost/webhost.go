//go:build js

package webhost

import (
	"encoding/json"
	"errors"
	"syscall/js"
)

// Has is whether the page has the function fn.
func Has(fn string) bool {
	return js.Global().Get("macondoHost").Get(fn).Truthy()
}

// Call calls the page's function fn, which ends by calling back
// done(error, result), and waits for it: its result, or its error ("" is
// none).
func Call(fn string, args ...any) (string, error) {
	type reply struct{ err, result string }
	done := make(chan reply, 1)
	var cb js.Func
	cb = js.FuncOf(func(_ js.Value, a []js.Value) any {
		defer cb.Release()
		done <- reply{a[0].String(), a[1].String()}
		return nil
	})
	js.Global().Get("macondoHost").Call(fn, append(args, cb)...)
	r := <-done
	if r.err != "" {
		return "", errors.New(r.err)
	}
	return r.result, nil
}

// The page's records (web/library.ts's recordsHost): JSON strings by key,
// in the stores the page keeps for Go ("analyses", "games").

// Records are every record of store, as JSON strings.
func Records(store string) ([]string, error) {
	out, err := Call("recordsLoad", store)
	if err != nil {
		return nil, err
	}
	var raws []json.RawMessage
	if err := json.Unmarshal([]byte(out), &raws); err != nil {
		return nil, err
	}
	recs := make([]string, len(raws))
	for i, r := range raws {
		recs[i] = string(r)
	}
	return recs, nil
}

// Put writes record (JSON) under key in store.
func Put(store, key, record string) error {
	_, err := Call("recordsPut", store, key, record)
	return err
}

// Delete removes the record under key in store.
func Delete(store, key string) error {
	_, err := Call("recordsDelete", store, key)
	return err
}

