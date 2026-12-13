//go:build js

package explainer

import (
	"context"
	"errors"

	"github.com/Ingenimax/agent-sdk-go/pkg/interfaces"
)

// In the browser there are no providers' clients: their SDKs would be
// most of the app's size, and a key typed into a page is a key given away.
func (s *Service) createClient(ctx context.Context) (interfaces.LLM, error) {
	return nil, errors.New("explanations aren't available in the browser")
}
