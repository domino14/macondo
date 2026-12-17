// MAGPIE's census on one board, for each CGP on stdin (only the first
// four fields are used): the play scores and the board's leave values,
// round(num / den), as checksums, from leaves of zero and of the lexicon.
// The expected values of census.zig's "a board's census is MAGPIE's" test.
// Built and run by magpie_census.sh.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "impl/config.h"
#include "impl/cgp.h"
#include "impl/census.h"
#include "impl/census_play_scores.h"
#include "ent/game.h"
#include "ent/player.h"
#include "ent/thread_control.h"
#include "util/io_util.h"

static void run(Config *config, const char *cmd) {
  ErrorStack *es = error_stack_create();
  thread_control_set_status(config_get_thread_control(config), THREAD_CONTROL_STATUS_STARTED);
  config_load_command(config, cmd, es);
  config_execute_command(config, es);
  if (!error_stack_is_empty(es)) { error_stack_print_and_reset(es); exit(1); }
  error_stack_destroy(es);
}

int main(int argc, char **argv) {
  ErrorStack *es = error_stack_create();
  ConfigArgs args = {.data_paths = argv[1], .settings_filename = NULL, .use_wmp = false};
  Config *config = config_create(&args, es);
  if (!error_stack_is_empty(es)) { error_stack_print_and_reset(es); return 1; }
  run(config, "set -lex CSW21 -ld english -wmp false -threads 1 -savesettings false");
  Game *game = config_game_create(config);
  const int nl = ld_get_size(game_get_ld(game));
  CensusLattice *lattice = census_lattice_create(nl, RACK_SIZE, es);
  const uint32_t size = census_lattice_get_size(lattice);
  CensusAddTable *at = census_add_table_create(lattice, 4);
  Equity *ps = malloc(sizeof(Equity) * size), *leave = malloc(sizeof(Equity) * size),
         *zero = calloc(size, sizeof(Equity)), *mos = malloc(sizeof(Equity) * size),
         *rb = malloc(sizeof(Equity) * size);
  CensusSums *sums = malloc(sizeof(CensusSums) * size);
  census_leaves_from_klv(lattice, player_get_klv(game_get_player(game, 0)), leave);
  census_max_over_subsets(lattice, at, leave, mos);
  uint64_t lsum = 0;
  for (uint32_t i = 0; i < size; i++) lsum += (uint64_t)(i + 1) * (uint64_t)(int64_t)leave[i];
  printf("leaves %llu\n", (unsigned long long)lsum);
  char line[4096];
  while (fgets(line, sizeof line, stdin)) {
    line[strcspn(line, "\n")] = 0;
    if (!*line) continue;
    char *p = line;
    for (int fields = 0; *p; p++) if (*p == ' ' && ++fields == 4) { *p = 0; break; }
    game_load_cgp(game, line, es);
    if (!error_stack_is_empty(es)) { error_stack_print_and_reset(es); return 1; }
    uint8_t unseen[64];
    census_get_unseen_tally(game, unseen);
    memset(ps, 0, sizeof(Equity) * size);
    census_play_scores_build(game, lattice, unseen, ps);
    uint64_t pck = 0; uint32_t pnz = 0;
    for (uint32_t i = 0; i < size; i++) { pck += (uint64_t)(i + 1) * (uint64_t)(int64_t)ps[i]; pnz += ps[i] != 0; }
    int pool = 0;
    for (int ml = 0; ml < nl; ml++) pool += unseen[ml];
    for (int mode = 0; mode < 2; mode++) {
      const bool null_leave = mode == 0;
      CensusApportionArgs a = {.lattice = lattice, .add_table = at, .play_scores = ps,
        .leave = null_leave ? zero : leave, .leave_max_over_subsets = null_leave ? NULL : mos,
        .unseen_tally = unseen, .null_leave = null_leave, .superset_sum = pool >= 36, .scatter = true};
      memset(sums, 0, sizeof(CensusSums) * size);
      census_apportion(&a, sums, rb);
      uint64_t vck = 0; uint32_t valued = 0;
      for (uint32_t i = 0; i < size; i++) {
        if (sums[i].den > 0) { vck += (uint64_t)(i + 1) * (uint64_t)(int64_t)round(sums[i].num / sums[i].den); valued++; }
      }
      printf("%s plays %u %llu values %u %llu\n", null_leave ? "null" : "leaves", pnz,
             (unsigned long long)pck, valued, (unsigned long long)vck);
    }
  }
  return 0;
}
