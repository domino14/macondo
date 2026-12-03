// Package lambdaevent is the request the bot server sends the bot Lambda,
// in a package of its own so that the Lambda imports nothing else of the
// bot server's.
package lambdaevent

// LambdaEvent asks the Lambda for a move in a position.
type LambdaEvent struct {
	CGP          string `json:"cgp"`
	BotType      int    `json:"botType"`
	ReplyChannel string `json:"replyChannel"`
	GameID       string `json:"gameId"`
	// RequestID is BotRequest.request_id, for the lambda to echo.
	RequestID string `json:"requestId,omitempty"`
}
