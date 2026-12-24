# Riffle

A no-limit hold'em postflop solver with a browser interface. The solver, the service and the page all run on your
own computer: nothing is sent anywhere, there is no account, and the service only answers requests from this
machine's own browser.

Riffle solves flops, turns and rivers for two players with your ranges, stacks and bet sizes, and shows the
strategy matrix, action frequencies, equity and EV, with node locks, runout reports and CSV/JSON export.

## Download

Ready-made builds for Windows and Linux (x86-64 with AVX2) are on the
[Releases page](https://github.com/rwt-9829/riffle/releases).

- **Windows:** unzip `Riffle-windows-x64.zip` and open `Riffle.exe`. The app opens in its own window (it uses
  Microsoft's WebView2, which Windows 11 includes; without it the app opens in your browser). The build is not
  code-signed, so Windows SmartScreen may ask before running it.
- **Linux:** `tar -xzf Riffle-linux-x64.tar.gz`, then run `Riffle/Riffle`. The app opens in your browser.

These are built by `.github/workflows/release.yml` with `app/desktop/build.py`.

## Run from source

    git clone https://github.com/rwt-9829/riffle
    cd riffle
    ./run.sh

The first run builds the solver (a few minutes), then the app opens at http://127.0.0.1:8765.

Requirements: Linux or macOS, Python 3.12+, GCC 11+ with OpenMP (`g++`). On Windows, use the download above or WSL.

On macOS, Apple's `g++` is clang without OpenMP, so install GCC and point the build at it:

    brew install gcc python
    CXX=g++-15 ./run.sh        # the g++-NN that brew installed

Options: `--port N`, `SOLVER_THREADS=N` (default: all cores), `PYTHON=python3.13`.

Tested on x86-64 Linux. R315, the solver for wide single-raised flops, needs an x86-64 CPU with AVX2; on other
machines those flops go to the sampling solver. The ARM build path (through SIMDe) is included but was not
re-tested for this release.

## What it does

- **Setup:** preflop spot presets (heads-up and six-max charts), board picker for a flop,
  turn or river, pot and stacks in big blinds, paintable 13x13 range editor with weights and text
  import, bet and raise sizes per street, a stopping rule: a time budget in seconds (any length) or a fixed iteration count.
- **Output:** 13x13 strategy matrix, action frequencies, per-combo strategy, equity, and EV per hand and
  per action. Click an action to walk the tree; at the end of a street pick the next card and the
  following street is solved from the ranges that reach it.
- **Analysis:** every combo is labelled with its made hand (set, two pair, top pair and so on), its draw
  and an equity bucket. Breakdown shows strategy, equity and EV per group and filters the matrix to a
  group on click; Ranges compares both players' shares of each group; Graph is the equity distribution
  of both ranges; the strip under the matrix is every combo sorted by equity and coloured by its
  strategy. Click an action's colour square to see only the hands that take it, and Copy range to get
  the range on screen as text.
- **Keyboard:** press Keys in the header for the list. Paper and ink themes switch with T.
- **Export:** CSV of the node on screen, JSON of the whole street.
- **Speed:** solves are cached by their exact inputs under `app/data/`; the whole street comes back at once, so
  moving through the tree does not re-solve.

## Node locks

Press `L` (or Lock) at any decision of the solved street. Set the brush to an action mix, paint hands in the matrix
or use Paint whole range; with a Breakdown filter on, only the filtered combos change. Hands left unpainted keep
what they play now. Lock and re-solve holds that decision fixed and solves everything else around it. Locked
decisions are marked in the action line, the top right shows the EV change against the unlocked solve, and Unlock
removes a lock. Several decisions can be locked at once.

- Turn and river: exploitability is measured with the lock held, so it shows what the locked player gives up.
- Flop: the re-solve is always flop-only with EV against fixed later play. Hands that differ only by suits the
  board does not use are locked to the same strategy.
- An action the lock never takes has no EV: the play after it is never reached, so it is not solved.
- To lock a turn or river decision, deal that card first and lock there.

## Which solver runs

There is one Solve button and no solver setting. `app/server/search.py` picks the engine from the spot:

| Spot | Engine | Source |
|---|---|---|
| Turn, river, and flops with narrow ranges (up to 10,000 hand pairs) | whole remaining hand, exact | `solver/src/nlhe/cpp`, `solver/src/fast30` |
| Unopened flop, stacks at least 8 times the pot, tree too wide for the exact tables (single-raised pots) | R315 | `solver/src/r315` |
| Other wide flops (three-bet and four-bet pots), and any locked flop | flop search with later streets sampled, plus an EV pass | `solver/src/menu57`, `solver/src/ev63` |

R315 runs for the whole time budget and writes no EV, so those flops show none. It was developed and measured on
a 100bb single-raised benchmark tree; the app also sends it custom ranges, sizes and stacks, which is untested for
accuracy. Very concentrated ranges gave large errors in testing (narrow ranges go to the exact engine instead).
The "8 times the pot" rule is the app's own stand-in for "single-raised".

## Runout report

Runouts panel (`U`): at a decision where an action ends the street, pick that action. The next street is solved for
every card that can come, in the background, with its own time budget per card (default 3 s). The 13 x 4 card grid
shows a player's equity or EV, or how often the first player bets, with that player's action mix as a bar. Click a
card to open its solve. Cards that differ only by a suit the board does not use are solved once. Only the numbers
are stored (a solved turn is about 150 MB), so opening a card solves it again.

## EV and exploitability

| Spot | EV | Accuracy figure |
|---|---|---|
| River, turn | yes | engine-measured exploitability |
| Flop, narrow ranges (up to 10,000 hand pairs, e.g. 4-bet pots) | yes | engine-measured exploitability; check it, it may not converge in the time budget |
| Flop, wide ranges, three-bet and four-bet pots | yes, against fixed later play | flop gain per seat, not exploitability |
| Flop, wide ranges, single-raised pots (R315) | no | none shown |

A wide flop is solved for the flop strategy, with later streets sampled, to stay within seconds and
4 GB. After the solve the engine makes one extra pass over every turn and river card with its final
turn and river play held fixed, and prices every flop action for every hand against it. This runs
after the solve and is not taken from the time budget, so a flop takes up to 0.75 s longer than its budget. "Flop gain"
is what each seat could win by changing only its flop play against that same fixed later play. It says
nothing about how good the turn and river play is, so it is not exploitability of the whole hand.
EV is chips won including the pot, shown in big blinds. The exploitability figure is the engine's own
best-response measurement on the solved betting tree, not a certification.

## Layout

- `app/server/`: `solver.py` validates a setup and runs the engine as a subprocess, `search.py` picks the engine,
  `policy.py` reads its output, `app.py` is the local HTTP service.
- `app/engine/`: two small native helpers (check-down equity and per-hand EV), and the build steps that add node
  locks, per-decision flop EV and the live iteration count to the solver programs.
- `app/web/`: the page, plain HTML/CSS/JS with no dependencies.
- `app/desktop/`: packaging of the downloads (PyInstaller), and the check that solves with a finished package.
- `app/tests/`: run `.venv/bin/python -m unittest` from `app/`.
- `solver/src/`: C++ sources of the solver programs. `solver/build.sh` compiles them into `solver/build/`.
- `solver/*.py`, `solver/*.json`: the scripts and settings that prepare a solve and read its result.
  `solver/forest/tree.bin` is the model that sets the flop solver's starting strategy.

The solver sources are the output of a long research process, flattened into the final code. File and option names
carry the numbers of the experiments they came from (`query30.py`, `plan59.py`, `pay115.h` and so on).

## Support

Riffle is free. If it helps you and you want to support the work, donations are welcome on the **Ethereum network**
(ETH, or tokens such as USDT and USDC sent over Ethereum):

    0x98C57057f54a9877E3c7249Adb053E943aF98FeF

Please send on Ethereum mainnet only; funds sent to this address over another network may not be recoverable.

## Licence

GPL-3.0, see [LICENSE](LICENSE). The fonts in `app/web/fonts` (Archivo, IBM Plex Mono) are under the SIL Open Font
License. `solver/vendor` holds [SIMDe](https://github.com/simd-everywhere/simde) (MIT), used only for ARM builds.

Contact: @rwt9829 on Discord, @retweetrwt on X, rwt9829@gmail.com.
