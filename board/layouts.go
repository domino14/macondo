package board

var (
	// CrosswordGameBoard is a board for a fun Crossword Game, featuring lots
	// of wingos and blonks.
	CrosswordGameBoard []string
	// SuperCrosswordGameBoard is a board for a bigger Crossword game, featuring
	// even more wingos and blonks.
	SuperCrosswordGameBoard []string
	// OMGNumsBoard is OMGNums' board, the crossword game of equations:
	// the Crossword Game's, with triple letter squares in place of four
	// double words and a triple letter square at the center.
	OMGNumsBoard []string
)

const (
	CrosswordGameLayout      = "CrosswordGame"
	SuperCrosswordGameLayout = "SuperCrosswordGame"
	OMGNumsLayout            = "OMGNums"
)

func init() {
	CrosswordGameBoard = []string{
		`=  '   =   '  =`,
		` -   "   "   - `,
		`  -   ' '   -  `,
		`'  -   '   -  '`,
		`    -     -    `,
		` "   "   "   " `,
		`  '   ' '   '  `,
		`=  '   -   '  =`,
		`  '   ' '   '  `,
		` "   "   "   " `,
		`    -     -    `,
		`'  -   '   -  '`,
		`  -   ' '   -  `,
		` -   "   "   - `,
		`=  '   =   '  =`,
	}
	OMGNumsBoard = []string{
		`=  '   =   '  =`,
		` -   "   "   - `,
		`  -   ' '   -  `,
		`'  -   '   -  '`,
		`    "     "    `,
		` "   "   "   " `,
		`  '   ' '   '  `,
		`=  '   "   '  =`,
		`  '   ' '   '  `,
		` "   "   "   " `,
		`    "     "    `,
		`'  -   '   -  '`,
		`  -   ' '   -  `,
		` -   "   "   - `,
		`=  '   =   '  =`,
	}
	SuperCrosswordGameBoard = []string{
		`~  '   =  '  =   '  ~`,
		` -  "   -   -   "  - `,
		`  -  ^   - -   ^  -  `,
		`'  =  '   =   '  =  '`,
		` "  -   "   "   -  " `,
		`  ^  -   ' '   -  ^  `,
		`   '  -   '   -  '   `,
		`=      -     -      =`,
		` -  "   "   "   "  - `,
		`  -  '   ' '   '  -  `,
		`'  =  '   -   '  =  '`,
		`  -  '   ' '   '  -  `,
		` -  "   "   "   "  - `,
		`=      -     -      =`,
		`   '  -   '   -  '   `,
		`  ^  -   ' '   -  ^  `,
		` "  -   "   "   -  " `,
		`'  =  '   =   '  =  '`,
		`  -  ^   - -   ^  -  `,
		` -  "   -   -   "  - `,
		`~  '   =  '  =   '  ~`,
	}
}
