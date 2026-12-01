#!/usr/bin/env bash
# Two ML bots head to head, each querying its own Triton model
# (tritonModel): by default the two shipped nets, macondo-tf-selfplay as
# player 1 and macondo-tf as player 2. 100k game pairs, both with top 50 and
# the decided-game rule, both searching close endgames (QUICK_ENDGAME plies,
# margin 60; 0 or empty for static endgames).
#   M1, M2, PAIRS (100000), THREADS (12), LEXICON (NWL23), EXP, QUICK_ENDGAME
cd "$(dirname "$0")"
REPO=$(cd .. && pwd)
M1=${M1:-macondo-tf-selfplay}; M2=${M2:-macondo-tf}
LEXICON=${LEXICON:-NWL23}
PAIRS=${PAIRS:-100000}; THREADS=${THREADS:-12}
QUICK_ENDGAME=${QUICK_ENDGAME-2}
EXP=${EXP:-tf-${M1#macondo-nn-tf-}-v-${M2#macondo-nn-tf-}-pairs}
log() { echo "$(date '+%F %T') $*"; }
settings() {
    local qe=""
    [ -n "$QUICK_ENDGAME" ] && [ "$QUICK_ENDGAME" != 0 ] && qe=", \"quickEndgamePlies\": $QUICK_ENDGAME, \"quickEndgameMargin\": 60, \"quickEndgameCapMs\": 250"
    cat <<EOF
{"lexicon": "$LEXICON", "numGames": $PAIRS, "gamePairs": true, "threads": $THREADS,
 "block": true, "experimentId": "$EXP",
 "player1": {"botCode": "FAST_ML_BOT", "tritonModel": "$M1"$qe},
 "player2": {"botCode": "FAST_ML_BOT", "tritonModel": "$M2"$qe}}
EOF
}
./triton-models.sh load $M1 1 && ./triton-models.sh load $M2 1 || { log "could not load the models"; exit 1; }
cd "$REPO"
log "starting paired match: FAST_ML_BOT($M1) vs FAST_ML_BOT($M2), $LEXICON, $PAIRS pairs, $THREADS threads"
env MACONDO_TRITON_USE_TRITON=true MACONDO_TRITON_URL=localhost:8101 \
    MACONDO_TRITON_MODEL_NAME=$M1 MACONDO_TRITON_MODEL_VERSION=1 \
    ./bin/shell autoplay "$(settings)" > $EXP.log 2>&1 < /dev/null
log "match done: $(python3 pytorch/pairs-stats.py games-$EXP.txt | tail -1)"
cd pytorch && ./triton-models.sh unload $M1; ./triton-models.sh unload $M2
