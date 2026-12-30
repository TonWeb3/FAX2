"""Every setting of the simulator, with what it does. One table (DEFAULTS) is the only place a setting is defined:
settings.toml is written from it (python sim_run.py --defaults), a typo in a settings file stops the run, and each run
records every value it used (runs/<name>/settings_used.json).

A value is (default, "what it does"). Sections are the first level; names are the second."""
import copy
import json
import os
import re

try:
    import tomllib
except ImportError:                                   # Python 3.10 and older
    tomllib = None

VERSION = "2.4"

DEFAULTS = {
    "run": {
        "name": ("base", "the run's name: its folder is <out>/<name>"),
        "bot": ("", "the bot's folder (main.py, bot/, templates/). Its code is copied into the run's folder; its config.json is "
                    "read with every key, password, token and address blanked"),
        "config": ("", "another config.json to start from instead of the bot's own (also read with its secrets blanked)"),
        "data": ("data/prepared", "the prepared data (sim_prepare.py writes it)"),
        "out": ("runs", "where runs are written"),
        "start": ("", "first moment bets are allowed, UTC, e.g. 2026-05-01 or 2026-05-01T12:00:00"),
        "end": ("", "last moment bets are allowed, UTC (not included)"),
        "warmup_min": (20.0, "minutes replayed before start with trading stopped, so candles, books and prices are in"),
        "tail_min": (20.0, "minutes replayed after end with trading stopped, so open bets settle and are redeemed"),
        "seed": (1, "the seed of every random draw (delays, failures). Same seed, same data, same settings: the same bets"),
        "speed": (0.0, "how long the WAITING between two things takes on the wall, as a number of times real time. ANY "
                       "number: 1 real time, 2 twice as fast, 24 a day in an hour, 168 a week in an hour, 0.5 half speed, "
                       "0 the waiting takes no time (as fast as the bot's own code goes). It can be said in words too: "
                       "\"7d in 1h\", \"1d/1h\", \"24x\", \"real\", \"max\". Every recorded message and every one of the "
                       "bot's timers is played at its own moment at any speed; only the waiting changes. The bot's own "
                       "work is never shortened (think.mode). A run that cannot hold the pace falls behind it and says "
                       "so in summary.json (clock.pace_held); its bets are the same"),
        "fit": ("", "the whole run (warm-up, period and tail) in this much real time: \"1h\", \"90m\", \"8h\". It works the "
                    "speed out from the run's own length and is used in place of speed (sim_run.py --in 1h)"),
        "speed_plan": ([], "changes of pace inside the run: a list of [when, speed], e.g. [[\"2026-12-09T14:00:00\", 1], "
                           "[\"2026-12-09T14:10:00\", 100]]: real time from 14:00, 100 times faster from 14:10; before the "
                           "first entry the run's own speed. when is a UTC time, \"start\" or \"end\" (sim_run.py --speed-at "
                           "TIME=SPEED, as often as needed)"),
        "speed_control": (True, "the run watches a file named speed in its own folder while it runs: write a speed into it "
                                "to change the pace from there on, or pause / resume (python sim_speed.py RUN 60). false: "
                                "the pace cannot be changed from outside"),
        "warmup_speed": (-1.0, "the pace of the warm-up (the minutes before start) when it is to differ from speed. -1: the "
                               "same as speed. 0: the warm-up's waiting takes no time, so a run in real time is in real "
                               "time from its start on and you do not sit through the warm-up (sim_run.py --warmup-speed 0)"),
        "plugins": ([], "plug-in files for this run (sim_run.py --plugin FILE, as often as needed): a file that changes the "
                        "bot for one version with no edit to the bot, or switches it on and off (SIM.md section 11)"),
        "shadow": ("", "the folder of an always-on run of the same period (sim_run.py --shadow RUN): what the bot does with "
                       "no switch. A switch plug-in can look at its bets and results up to the present moment"),
        "stdout": (False, "print the bot's own log lines while it runs (they always go to the run's logs/app.log)"),
        "progress_s": (20.0, "print one progress line every this many real seconds (0: none)"),
        "keep_state": (True, "keep the bot's own state_data.json and logs/ in the run's folder"),
    },
    "bot": {
        "timeframe": (15, "the bot's market length in minutes: 15 or 5 (config.json trading.candle_window_minutes)"),
        "symbol": ("BTCUSDT", "the bot's symbol"),
        "live": (True, "true: live copies are simulated too (the bot runs in hybrid mode with a made-up key and a "
                       "simulated wallet). false: paper only (no orders; about as fast, the bot's own work is most of a run)"),
        "key_in_paper": (True, "a paper-only run still gives the bot a made-up key, so it logs in to Polymarket's price "
                               "stream as your hybrid bot does and takes the same strike and results. false: no key at "
                               "all, the bot as it runs with an empty private key (its own strike, its own results)"),
        "paper_balance": (1000.0, "paper balance at the start"),
        "live_balance": (1000.0, "simulated wallet's dollars at the start"),
        "start_trading": (True, "press the bot's Start at run.start (false: it stays stopped, feeds only)"),
        "telegram": (False, "(2.1) the bot's Telegram is on: a made-up token and one made-up subscriber, so every message the bot sends "
                            "(its balance alert, a Balance Limits alert, a kit's messages) goes to the simulator's stand-in and into "
                            "telegram.txt. Nothing leaves this computer. false: the bot's Telegram is off, as up to 2.0"),
        "set": ({}, "config.json settings for this version, by their own names with dots, e.g. "
                    "{\"ev.min_prob\" = 0.57, \"copy_fak.cap_cents\" = 7}"),
        "consts": ({}, "constants written into the bot's code, set for this version without editing a file: "
                       "{\"bot.engines.IMPULSE_VOL_MULT\" = 0.5, \"bot.engines.LATE_CUTOFF_15M_S\" = 60}. The name is the "
                       "module and the constant as the code has them; a name that is not there stops the run. Also (2.2) a "
                       "number written inside a call, as module.function.call.keyword, and (2.3) a number an object of a "
                       "module holds, as module.object.NAME: {\"bot.config.settings.RSI_PERIOD\" = 10}, and (2.4) a list of numbers "
                       "the code holds, given whole: {\"main.CONFIRM_WAITS_S\" = [0.25, 0.5]}. A module the bot loads only "
                       "when it needs it (bot/rest_keeper.py) is loaded for its constant: "
                       "{\"bot.rest_keeper.KEEP_REST_GTD\" = true}"),
        "force": ({"telegram.enabled": False},
                  "config.json settings the simulator sets whatever the version says (Telegram has nowhere to send). "
                  "Up to 2.3 inputs.book_thread was forced off as well: a feed in a thread and loop of its own could "
                  "not run on the simulated clock. From 2.4 it can (a second simulated loop: tog_sim/clock.py SubLoop; "
                  "think.hop_us), so the bot's own switch decides; to run a version with the book feed on the bot's "
                  "main loop whatever its config says, put \"inputs.book_thread\" = false back here. Up to 1.5 "
                  "inputs.delay_log was forced off too; from 1.6 the bot's own FEED DELAY log works here and reads "
                  "Polymarket's own time stamps"),
    },
    "feeds": {
        "binance_ms": (0.0, "added to every Binance message's arrival time, ms (your server's distance from Binance "
                            "against the recorder's)"),
        "book_ms": (0.0, "added to every Polymarket book message's arrival time, ms"),
        "oracle_ms": (0.0, "added to every settlement-price message's arrival time, ms"),
        "jitter_ms": (0.0, "each message's arrival gets a random extra of 0 to this many ms (drawn from run.seed)"),
        "path_spread_ms": (0.0, "(2.4) each CONNECTION of the bot is a path of its own: a message reaches each connection "
                                "with that connection's own extra of 0 to this many ms, which wanders (a new level every "
                                "path_wander_s, drawn from run.seed for that connection, a straight line in between; "
                                "tog_sim/paths.py). With two connections to a feed (your bot's inputs.binance_both, "
                                "inputs.book_both) the two copies of a message arrive apart and which is first changes "
                                "over time; the bot's own code then takes the earlier one, as on a server. 0: every "
                                "connection gets a message at the same instant (as up to 2.3)"),
        "path_wander_s": (1.0, "(2.4) how often a connection's extra delay heads for a new level. Never under twice "
                               "path_spread_ms (the delay may not change faster than time passes, or a message would "
                               "overtake the one before it): a smaller number is raised to that"),
        "book_again": ("new", "(2.4) the bot sends its whole list of tokens on the book socket AGAIN (the 17 Dec bot does when "
                              "its ev.use_clob_ws_book is off): which books come back. new: one for each token the list adds "
                              "(as up to 2.3). all: one for every token in it, as the opening frame brings. Polymarket's "
                              "documentation says what an opening frame and a later \"subscribe\" bring, and not this"),
        "initial_dump": (True, "(2.4) an opening frame that says \"initial_dump\": false gets no books for its tokens, as "
                               "Polymarket documents (a later \"subscribe\" always brings them). false: the books come anyway"),
        "tick_events": (True, "(2.4) a tick_size_change message to a token's sockets when the top of its book is first past "
                              "Polymarket's limits (an ask under 0.04 or a bid over 0.96: the tick is 0.001 from then on), "
                              "and Polymarket's /book and /tick-size answers say the tick of the moment. The recording has "
                              "no such event of Polymarket's own: the moment is the first recorded row past a limit. "
                              "false: no such message, the tick is always 0.01 (as up to 2.3)"),
        "new_market_s": (-1.0, "(2.4) a new_market message to the book sockets that asked for the custom features "
                               "(custom_feature_enabled: the 17 Dec bot's inputs.top_of_book), this many seconds before a "
                               "market of the data starts. -1: at the moment the recording first has a book row of the "
                               "market (it existed by then; when Polymarket made it is not in the recording). 0: not sent. "
                               "The real feed tells of every market Polymarket makes: only the data's are known here"),
        "resolved_events": (True, "(2.4) a market_resolved message to those sockets when the simulated Polymarket has a "
                                  "market's result (exchange.resolve_s after its end)"),
        "resolved_to": ("subscribed", "... to the sockets that follow one of the market's tokens (subscribed), or to every "
                                      "socket with the custom features (all). Which one the real feed does is not in "
                                      "Polymarket's documentation"),
        "reply_ms": ({}, "(2.4) how long after the bot SENDS something on a socket the far end's own answer is back, by "
                         "address text (\"\" = every address), e.g. {\"\" = 20, \"ws/market\" = 35}: the book a "
                         "subscription brings, the price stream's \"subscribed\" and its snapshot, a pong. Empty (as "
                         "up to 2.3): the answer is back the instant the bot sent. With a number, what the bot sends "
                         "takes effect that much later: the answer is back then, holding the state of that moment, and "
                         "nothing the feed sent before it is for this subscription (the recording's arrival times "
                         "already hold the way down). The connection's own path (address_ms, connection_ms, "
                         "path_spread_ms) comes on top. sockets.csv writes \"subscribed\" at the moment it took effect"),
        "connection_ms": ([], "(2.4) the bot's first, second, third ... connection open to ONE ADDRESS of a feed gets every "
                              "message this many ms later, e.g. [0, 2.5]: a second connection to the same address is 2.5 ms "
                              "behind the first (address_ms cannot tell the two apart; connections to two different "
                              "addresses are each the first to its own, and address_ms sets them apart). A connection past "
                              "the list's end takes its last number"),
        "use_receive_time": (True, "messages arrive at the recorder's receive time (local_timestamp_us) plus the offsets; "
                                   "false: at the exchange's own time plus the offsets"),
        "rest_lag_ms": (0.0, "a book or price asked for over REST (not the socket) is this many ms old when it is answered "
                             "(if Polymarket's REST runs behind its socket; your bot's paper price comes over REST when "
                             "ev.use_clob_ws_book is off)"),
        "price_buy": ("bid", "(2.2) which side of the book GET /price (and POST /prices) answers a BUY with. \"bid\": BUY is "
                             "the best bid and SELL the best ask, as Polymarket's API reference says "
                             "(https://docs.polymarket.com/api-reference/market-data/get-market-price). \"ask\": BUY is the "
                             "lowest ask and SELL the highest bid, as its order book guide says "
                             "(https://docs.polymarket.com/trading/orderbook). The two pages disagree, so both can be run. Your "
                             "bot asks /price for \"buy\" where it has no ask from the book feed: at a market's opening, and at "
                             "a later try of a live copy when the feed's ask is older than 1.5 s"),
        "book_levels": (0, "price levels a book message carries on each side. 0: every one the prepared data has (as "
                           "Polymarket sends the whole book). N: the best N"),
        "book_as": ("changes", "the shape a recorded book change reaches the bot in. changes: as Polymarket sends it: the whole "
                               "book when the bot asks and after a trade, otherwise a price_change message with only the "
                               "prices whose size changed, each with the best bid and ask. books: the whole book at every "
                               "change (how the simulator worked up to 1.5). The bot's book is the same either way at "
                               "every moment; the code of the bot that runs is not (its inputs.book_light acts on price "
                               "changes only)"),
        "address_ms": ({}, "a socket whose address has this text in it gets every message this many ms later than "
                           "recorded, e.g. {\"data-stream.binance.vision\" = 4.0}. The recording has one arrival per "
                           "message: which of two addresses of one stream is first is not in it, so without this the "
                           "bot's inputs.binance_both, binance_first and book_both change nothing in a run"),
        "seq": ("auto", "(2.1) the market feed's sequence numbers (docs.polymarket.com/nex/market-feed-sequencing): each price_changes "
                        "entry, and each whole book sent after a trade, carries \"epoch\" (the publisher's id) and \"seq\" (a counter "
                        "that goes up by one per level change, from 1); the book sent when a token is asked for carries neither. "
                        "\"auto\": on from exchange.nex_from, off before it; \"on\" / \"off\": always / never. The counter is "
                        "one per token with changes_per = \"token\" and one per market with changes_per = \"market\""),
        "changes_per": ("token", "(2.2) how a change of the book reaches the bot. \"token\": each token's own recording sends its "
                                 "own price_change messages, one outcome in each, with a counter of its own (2.1). \"market\": as "
                                 "Polymarket sends them: ONE message per change, holding the change and its mirror on the other "
                                 "outcome (a bid for Up at 0.53 is an ask for Down at 0.47), and the two share one sequence number "
                                 "from a counter per market, so each outcome's numbers have no holes. The message goes out the "
                                 "moment the first of the two recordings shows the change; when the other recording's own row "
                                 "comes it changes nothing more. The books the bot holds are the same either way at every moment "
                                 "the two recordings agree; the bot gets one message where \"token\" gives it two"),
        "one_book": ("auto", "(2.2) Polymarket keeps ONE book per market; a recording has a row per outcome for the same change, "
                             "and the two can be out of step. \"on\": each outcome's book is the latest row to arrive of EITHER "
                             "recording, the other's seen through the mirror (store.one_book): for the feed, for the exchange "
                             "your orders meet, and for the sweep's layout alike. Two recordings that are exact mirrors in step "
                             "are read as they are. \"auto\": on with changes_per = \"market\", off otherwise; \"off\": each "
                             "outcome from its own recording alone"),
        "seq_on_snapshot": (False, "(2.2) the book a socket gets when it asks for a token carries \"epoch\" and the \"seq\" of the "
                                   "last change in it, as Polymarket's page on sequencing describes it, so a client can drop the "
                                   "changes it already has. false: that book carries neither (as a capture of 15 Dec 2026 had it)"),
        "seq_lose_share": (0.0, "(2.2) the share of price_change messages that never reach a socket (each socket draws for itself, "
                                "the run's seed decides). The counter goes on, so the next message shows a hole and a careful client "
                                "asks for the book again (unsubscribe, subscribe: it is sent the book at once). Your bot reads no "
                                "counter: for it a lost message is a book that is wrong until the next whole book"),
        "seq_lose_at": ([], "(2.2) ... or moments (UTC) at which each socket loses its next price_change message"),
        "seq_on_books": (True, "... a whole book sent after a trade carries the two fields (as documented). false: only price_changes "
                               "entries do (as a capture of 15 Dec 2026 had it)"),
        "seq_restarts": ([], "... moments (UTC) at which the publisher restarts: a new epoch, every counter back to 1, and the next "
                             "message of each token is its whole book. An outage of the kind \"engine\" does this by itself at its end"),
        "hash_empty_from": ("2026-12-29T15:00:00", "(2.1) from this moment (UTC) the \"hash\" of a book message is \"\" (Polymarket "
                                                   "kept the key and emptied it in the window of 29 Dec 2026 15:00 to 16:00 UTC). "
                                                   "\"\": never empty"),
        "book_coalesce_ms": (0.0, "0: every recorded book change is a message. N: at most one book message per token every "
                                  "N ms, the newest (faster runs; the bot sees fewer in-between books)"),
        "kline_every_s": (2.0, "Binance candle messages are sent this often while the candle changes, as Binance does"),
        "binance_quotes": (True, "replay Binance's best bid/ask messages when the prepared data has them (every message "
                                 "with its sizes when it was prepared by 1.6 or later; sim_prepare.py --quotes)"),
        "twap_window_s": (60.0, "the price stream's average: the mean of the settlement price over this many seconds"),
        "gamma_lists_closed": (False, "Polymarket's market list (GET /markets?slug=...) leaves a closed market out unless closed ones are "
                                      "asked for, so the bot's own look at a bet's market never sees it closed (its trades are booked on "
                                      "the price stream's averages or by its fallback, never as \"polymarket_settled\"). true: the list "
                                      "does give the closed market, with its result, and the bot books a bet on it at its first look "
                                      "after the market is resolved: a what-if, in case Polymarket changes that"),
        "price_stream_snapshot": (120, "when the bot subscribes to the price stream it is sent this many of the latest points of "
                                       "each channel at once (after a reconnection that is how it learns a window's opening "
                                       "average it missed, if it is that recent). 0: nothing, only what comes from then on"),
        "other_timeframe": (True, "serve the other timeframe's market too when its data is there (the bot follows both)"),
        "together": (True, "messages that are due at the same moment, or that arrived while the bot was at work, are handed "
                           "over together and the bot looks once after the last of them. That is what its event loop does: "
                           "a reader is given every message already received before anything else runs. false: one message "
                           "at a time with a look after each (how the simulator worked up to version 1.1)"),
    },
    "think": {
        "mode": ("fixed", "how the bot's own working time is counted. It is never shortened, at any run.speed. fixed: the "
                          "microseconds below, the same on any machine, so a run repeats exactly. measured: the real "
                          "time each step took here, times scale (runs then differ a little each time). real: the clock "
                          "runs with the real one while the bot's code runs, as on a real machine; with run.speed = 1 the "
                          "simulated clock is then the real clock shifted to the recording, nothing sped up and nothing "
                          "modelled about the bot's own time (sim_run.py --real-time). zero: not counted"),
        "scale": (1.0, "measured mode: your live server's speed against this machine's"),
        "binance_us": (4.9, "fixed mode: microseconds of the bot's time per Binance message (its first copy): what one MORE "
                             "message adds to a stretch of work; what the bot does once per wake is wake_us below. As they "
                             "come, the [think] numbers are what the code of the bot of 17 Dec 2026 took on the 2-core machine "
                             "the simulator was built on, one run alone (measured 20 Dec 2026 by sim_calibrate.py --think; up "
                             "to 2.3 one number per message stood for both, 90, 65, 200, 25, and 330 per timer, which fit a "
                             "bot with one connection per feed and charged a burst of messages a wake each); every run's summary.json "
                             "has what it takes on yours (speed.bot_work_us_here), and sim_calibrate.py --think turns "
                             "that into these settings"),
        "book_us": (35.0, "fixed mode: per Polymarket book or trade message (its first copy)"),
        "oracle_us": (17.3, "fixed mode: per settlement-price message"),
        "kline_us": (6.9, "fixed mode: per candle message"),
        "timer_us": (196.0, "fixed mode: each time the bot wakes on one of its own timers that has no line in task_us below "
                            "(as it comes: the average over every timer wake of the 17 Dec bot)"),
        "copy_us": ({"binance": 2.6, "book": 26.8},
                    "(2.4) fixed mode: the bot's time for each FURTHER copy of a message that reaches it over a second "
                    "connection to the same feed (inputs.binance_both: the copy is thrown away; inputs.book_both: the "
                    "second connection keeps a book of its own). By feed: binance, book, kline, oracle, hl. A feed not "
                    "named: a copy costs what a first copy does"),
        "top_us": (18.3, "(2.4) fixed mode: per top-of-book message (best_bid_ask) handed to a connection that asked for them "
                        "(inputs.top_of_book)"),
        "pong_us": (1.3, "(2.4) fixed mode: per frame that is no message and that one of the bot's sockets reads: a ping from the "
                         "far end (Binance every 20 s, Polymarket's price stream every 25 s: [connections]), the pong to a ping "
                         "of its own (aiohttp's heartbeat), the text PONG Polymarket's book socket answers the bot's PING with. "
                         "As it comes: what waking a reading task for a frame it throws away took on the machine the simulator "
                         "was built on (21 Dec 2026)"),
        "loop_phase_s": (0.0, "(2.4) where the whole seconds of the bot's LOOP clock fall against the wall clock's, 0 to 1 s. "
                              "aiohttp sets its heartbeat's timers (ws_connect(heartbeat=...): the next ping, the wait for the "
                              "pong) to whole seconds of the event loop's clock when they are more than 5 s away, and that "
                              "clock is the machine's monotonic clock, which starts wherever it started: a socket that has "
                              "gone silent is given up up to a second later than the sum of the two waits, and exactly when "
                              "goes by this. 0: the loop's whole seconds are the wall clock's"),
        "stuck_s": (300.0, "(2.4) a bot that HANGS. A piece of the bot's work that has not come back to its loop in this many REAL "
                           "seconds (an endless `while`, a wait that never ends) is a bot that hangs, as on a server: the "
                           "simulator writes down where it is stuck (summary.json: hung, with the lines of its stack), stops that "
                           "piece and runs on. The bot's own loop hung: nothing of the bot's runs on it any more (no order, no "
                           "cancel, no booking, no log line, its buttons answer nobody); the simulated world goes on to the "
                           "run's end, and so do the bot's threads. A thread of the bot's hung: whoever waits for it waits for "
                           "ever, the rest of the bot goes on, and each stretch of its work waits Python's switch interval "
                           "(5 ms) for the interpreter first, and once more for every 5 ms it lasts (the hung piece spins and "
                           "takes the interpreter in turns: a model of the interpreter's lock). The limit is REAL time on this "
                           "machine: a bot that truly computes for minutes in one piece needs a higher number. 0: no watchdog "
                           "(a hung bot then hangs the run with it, as before 2.4)"),
        "runaway_s": (5.0, "(2.4) a loop of the bot's that SPINS: it has worked this many REAL seconds without once waiting "
                           "(`await asyncio.sleep(0)` in a loop). Under counted costs (mode fixed or zero) no simulated time "
                           "would ever pass and the run would never end. From there to the loop's next wait its work is "
                           "counted as it comes: the real time it takes, times think.scale, moves the clock, and what is due by "
                           "then is handed over between two turns of the loop. Such stretches do not repeat to the digit "
                           "(summary.json: hung.loops_that_spun_without_waiting says when there were any). 0: off"),
        "hop_us": (40.0, "(2.4) fixed mode: a hand-over from one of the bot's threads to its main loop "
                         "(loop.call_soon_threadsafe: with inputs.book_thread the book feed's thread tells the main loop "
                         "\"a book changed\" once per burst of messages). Measured on the 2-core machine the simulator was "
                         "built on, from the call in one thread to the callback starting in the other, the main loop idle: "
                         "typically 36 to 38, on average 41 to 47"),
        "wake_us": ({"binance": 82.2, "binance_copy": 6.5, "book": 17.5, "book_copy": 13.4, "book_top": 71.1, "kline": 7.0, "oracle": 103.8,
                     "chain": 137.3},
                    "(2.4) fixed mode: once for each stretch of work in which the bot worked through at least one message "
                        "of a kind, by kind (binance, book, oracle, kline, chain, hl; binance_copy, book_copy, book_top): what the "
                        "bot does once per wake however many messages came (the TOG: its entry check after a price or a "
                        "book change). The per-message numbers above are then what one more message adds. "
                        "sim_calibrate.py --think measures both from a run (summary.json "
                        "speed.bot_work_per_message_us_here: wake:<kind>)"),
        "task_us": ({"update_loop": 1700.3, "fetch_other_tf_snapshot": 943.1, "fetch_polymarket_snapshot": 282.7,
                     "MakerManager.run_forever": 45.2, "Bridge.run_sync": 137.9, "live_balance_updater": 80.1, "_InBinance.start": 14.3,
                     "_InBook.start": 14.3, "run_forever": 14.3, "order_conn_keeper": 25.7, "_prefetch_next_market": 1776.1,
                     "fetch_order_book": 622.8, "_in_run_forever": 6.5,
                     "thread:PolymarketClobMarketStream._in_connect.<locals>.ping_loop": 58.4, "fetch_klines": 23153.3,
                     "PolymarketChainlinkStream.start.<locals>.ping_loop": 18.3, "fetch_clob_price": 164.3, "_or_watch_forever": 8.8,
                     "telegram_poller": 8.8, "order_answer": 847.4, "ChainlinkFetcher.fetch_chainlink_btc_usd": 994.4},
                    "(2.4) fixed mode: a timer wake by the TASK it wakes, in place of timer_us. As it comes: the 17 Dec bot's "
                    "tasks, measured (update_loop is its once-a-second pass; order_answer is its work on an order's answer; "
                    "the fetch_ tasks are its work on a read's answer). Another bot's tasks have other names: measure them. "
                    "The name is the task's "
                        "coroutine as Python names it (update_loop, Feed.run ...); a plain callback goes by its own name. "
                        "One number for every timer hides that a bot's once-a-second pass takes milliseconds while its other "
                        "timers take tens of microseconds: summary.json speed.bot_work_per_message_us_here lists every "
                        "task's timers as timer:<name>, and sim_calibrate.py --think writes this table"),
        "order_us": (200.0, "microseconds between the bot's decision and its order leaving (its SPEED line's "
                            "signal->send plus sign)"),
        "chain_us": (0.0, "(2.4) fixed mode: per message on the chain socket (a call's answer, a log), on top of wake_us's "
                          "chain. Measured for the 17 Dec bot (a run with chainlink.socket = \"on\"): an answer costs it "
                          "137 millionths of a second in all, and since one answer comes at a time the whole of it is "
                          "counted as the wake"),
        "hl_us": (60.0, "fixed mode: per Hyperliquid message (measure it for your bot: speed.bot_work_us_here)"),
        "clock_same": (True, "the bot's time.time() and the event loop's clock are the same number to the last digit. false (as "
                             "up to 2.0): about one move of the clock in fifteen, time.time() came out a quarter of a microsecond "
                             "before or after it, so a bot that sleeps to a deadline and then asks whether it is time was "
                             "sometimes told not yet, which a real timer never does"),
    },
    "latency": {
        "net_out_ms": (13.0, "your server to Polymarket, one way. As it comes: from your Dec 4-6 logs (orders refused at the "
                             "door came back in 27 to 46 ms, half within 34)"),
        "net_back_ms": (13.0, "Polymarket's answer back"),
        "net_sd_ms": (4.0, "spread of each network leg (never below a third of the leg)"),
        "front_ms": (8.0, "Polymarket's own checks before an order is held, booked or refused"),
        "taker_hold_ms": (150.0, "the hold Polymarket puts on an order that can match at once in the crypto up/down markets; "
                                 "it can't be cancelled meanwhile. 150 since Sep 4 by Polymarket's changelog (250 before). "
                                 "0: none"),
        "wait_model": ("table", "the wait inside Polymarket after the hold. \"table\": drawn from the measured tables in "
                                "wait_ms. \"lognormal\": from wait_median_ms and wait_sigma. \"none\": no wait"),
        "wait_ms": ({"5m_mid": [92, 345, 735, 890, 1190, 1381, 1476, 1821, 2205, 2616, 5374],
                     "5m_mid_again": [151, 186, 436, 562, 692, 818, 1005, 1317, 1813, 2161, 2946],
                     "5m_low": [21, 52, 120, 216, 287, 362, 478, 619, 850, 1126, 2845],
                     "15m_mid": [89, 123, 157, 231, 345, 459, 534, 609, 663, 695, 728],
                     "15m_low": [21, 38, 55, 66, 73, 80, 90, 101, 121, 152, 183]},
                    "measured waits, ms: each list is the wait's 0%, 10%, ... 100% points for one kind of order, "
                    "<minutes>m_mid (orders above wait_low_price), <minutes>m_low (at or under it), and ..._again (an order "
                    "within wait_again_s of the one before on the same market). The order's own kind is used when it has a "
                    "table; else the kind without _again; else mid / low without the minutes; else the lognormal. As it "
                    "comes: your Dec 4-6 logs, by sim_calibrate.py. The 5m tables come from 84, 34 and 86 orders; the 15m "
                    "ones from 5 orders each, so make them again from the 15m bot's own log"),
        "wait_low_price": (0.10, "orders at or under this price are the 'low' kind (long shots)"),
        "wait_again_s": (20.0, "an order sent within this many seconds of the one before on the same market is an 'again'"),
        "wait_x": (1.0, "every wait is multiplied by this (2: what if Polymarket is twice as slow)"),
        "wait_median_ms": (600.0, "lognormal model: the typical wait"),
        "wait_sigma": (0.8, "lognormal model: how long the tail is (0.8 puts 1 in 10 over 2.8x the median)"),
        "busy_x": (1.0, "the wait is multiplied by up to this when BTC has just jumped. 1: off. Off as it comes: in your "
                        "Dec 4-6 logs the wait did not grow with the size of the move just before the order"),
        "busy_move_usd": (60.0, "a BTC move this large over busy_window_s counts as a full jump"),
        "busy_window_s": (3.0, "the window the jump is measured over"),
        "answer_first": (False, "false: an order that can match is answered after the hold and the matching, with what "
                                "happened (in your logs no accepted order was answered in under 205 ms, while refused ones "
                                "came back in 34). true: a resting-type order (GTC / GTD) that can match is answered "
                                "\"delayed\" at once and matched afterwards"),
        "rest_ms": (40.0, "a read (an order's state, the trade list, the balance) there and back; it sees Polymarket as it "
                          "is half way"),
        "rest_sd_ms": (6.0, "spread of each read's and cancel's round trip (never under a third of it). The bot's own loop "
                            "waits on some reads, so this luck moves the instants it looks at the market, as on a real "
                            "server; other seeds give other instants. 0: every read takes exactly rest_ms"),
        "cancel_ms": (40.0, "a cancel there and back; it acts half way. An order can't be cancelled during its hold"),
        "trade_list_lag_ms": (400.0, "a fill shows in the trade list this long after it happened"),
        "client_timeout_s": (10.0, "(2.4) the bot's order client gives up on a read or a cancel after this long (your bot: "
                                   "bot/clob_trader.py makes its client with timeout=10.0). A request a rate limit holds back "
                                   "(rate_limits.over = \"throttle\") past it is dropped where it waits and the bot gets a "
                                   "time-out; one that was let in but whose answer comes too late has acted, and the bot "
                                   "still gets the time-out. 0: it waits for ever (how every run up to 2.3 went)"),
        "user_feed_ms": (50.0, "(2.0) an order or trade event reaches a socket on Polymarket's user channel this long after "
                               "it happened (only a bot that opens that socket hears them: measure it from that bot's log)"),
        "fail_rate": (0.0, "share of orders that never reach Polymarket (a transport error comes back instead)"),
        "timeout_rate": (0.0, "share of orders whose answer is lost (the order still acts; the bot waits out its own timeout)"),
    },
    "exchange": {
        "fee_schedule": ([["2026-03-30T00:00:00", 0.07], ["2026-11-20T23:59:00", 0.05]],
                         "the taker fee coefficient from each date on (UTC): fee = shares x coefficient x price x (1 - price)"),
        "fee_in": ("usdc", "a buy's fee is paid in dollars on top (usdc) or taken out of the shares bought (shares)"),
        "min_shares": (5.0, "an order that rests needs at least this many shares"),
        "tick_check": (False, "(2.4) an order whose price is not a multiple of the token's tick of the moment (0.01; 0.001 "
                              "once feeds.tick_events has seen its book past the limits) is refused at the door, as "
                              "Polymarket refuses it. Off as it comes: the moment the tick changes is read from the "
                              "recording's rows, not from Polymarket's own event, so an order placed in the instant of "
                              "the change could be refused here and taken there (or the other way)"),
        "min_usd": (1.0, "an order that takes the book needs at least this many dollars"),
        "door_checks": (True, "refuse at the door what Polymarket refuses: not enough balance, under the minimum, a "
                              "post-only order that would cross, a closed market"),
        "match_book": ("match", "the book an order is matched against: \"match\" (as it is when the order's turn comes) or "
                                "\"send\" (as it was when the bot sent it)"),
        "sizes": (True, "an order takes at most the size recorded at each price. false: any size at the best price inside "
                        "its limit"),
        "rest_fills": (True, "a resting order can be filled by recorded trades and by the other side coming to its price"),
        "impact": (True, "what your own orders took stays gone from that price until the recorded book shows it refilled"),
        "trade_price": ("first", "the one price of a trade-list record of an order that took several prices at once: "
                                 "\"first\" (the best price it took), \"last\", \"limit\" (the order's own) or \"average\". "
                                 "Each price it took is in the record's maker_orders either way"),
        "impact_forget_s": (0.0, "... or until this many seconds have passed since your last take there (makers quote "
                                 "again). 0: only the recorded book's refill ends it"),
        "take_share": (1.0, "share of each recorded level your order may take (below 1: others get there first)"),
        "part_answer": ("live", "(2.4) the status in Polymarket's answer to a resting-type order (GTC / GTD) that traded on arrival "
                                "and whose rest went on the book: \"live\" (it is on the book; the amounts it traded are in "
                                "the answer all the same) or \"matched\" (it matched something). Polymarket's pages name both "
                                "words and do not say which such an order gets; the bot's code reads them differently "
                                "(main.py's own order loop takes \"matched\" as a fill and \"live\" as resting), so look "
                                "at a real answer in your logs and set it"),
        "queue_model": ("trades", "a resting order's place in line moves up: only when recorded trades use the size ahead of "
                                  "it (trades, the careful one) or also as that size shrinks (shrink)"),
        "queue_shrink_share": (0.5, "shrink model: this share of a level's shrinking counts as orders ahead of yours leaving"),
        "cross_fills": (True, "a resting bid fills at once when the recorded ask comes down to its price"),
        "resolve_s": ([35.0, 70.0], "a market is closed with its result this long after its window ends (drawn in this range)"),
        "resolve_other": ([], "markets Polymarket resolves the OTHER way from the recording: slugs (\"btc-updown-15m-1777703400\") or a "
                              "window's start (\"2026-05-02T06:30\": every market that starts then). It is the close call the bot's own "
                              "prices get wrong: what the bot booked and what Polymarket pays then differ, which is what the bot's "
                              "settlement.confirm_official is for"),
        "resolve_other_share": (0.0, "... or this share of all markets, drawn by the seed (0 to 1)"),
        "redeem_s": ([2.0, 8.0], "a redeem the bot asks for pays this long after it is asked (drawn in this range)"),
        "auto_redeem": (True, "winning shares the bot never redeemed are paid by themselves once the market has its result"),
        "auto_redeem_s": (60.0, "... this long after the result"),
        "expire_cancel": (True, "a GTD order is taken down at its expiry; every order when its market closes"),
        "drop_small_rest": (True, "an order that rests after it traded, with less left than min_shares, has that rest dropped: it "
                                  "does not go on the book (Polymarket's page on NEX says both engines do this; NEX "
                                  "sends a cancellation for it, the exchange before it sent nothing). false: any rest "
                                  "goes on the book, as the simulator had it up to 2.0"),
        "nex_from": ("2026-12-14T06:00:00", "the moment Polymarket's exchange became NEX (UTC): a setting that says \"auto\" "
                                            "is the old exchange's up to here and NEX's from here on"),
        "share_decimals": ("auto", "how finely a taking order's fill at a price is counted, in decimals of a share. \"auto\": 2 "
                                   "(hundredths) before NEX and 6 from NEX on, whose books hold sizes of up to six decimals "
                                   "that are not rounded to 0.01 (docs.polymarket.com/nex/trading-reference). Or the number. "
                                   "sim_look.py --sizes says what your own recorded days hold"),
        "dust_shares": ("auto", "a remainder at or under this many shares ends an order. \"auto\": 0.005 before NEX (as the "
                                "simulator always had it) and 0.01 from NEX on (\"a remainder smaller than 0.01 is "
                                "canceled\"). Or the number"),
        "self_match": ("auto", "what happens when an order of yours reaches one of your own resting orders. "
                               "\"cancel_incoming\": the rest of the incoming order is cancelled and what it filled before "
                               "is kept (NEX's rule: docs.polymarket.com/nex/trading-reference). \"cancel_resting\": the "
                               "resting one is cancelled and the incoming goes on (other venues). \"cancel_both\". "
                               "\"off\": your own resting orders are never in the way of your own taking orders (the "
                               "simulator up to 2.0; what the exchange before NEX did is not documented). \"auto\": off "
                               "before NEX, cancel_incoming from NEX on"),
        "self_match_mirror": (True, "... and a resting BUY of the other outcome counts too: it stands in this book as a "
                                    "sell at 1 minus its price, because Polymarket pairs a buy of Up with a buy of Down. "
                                    "NEX's page does not say this in so many words: it follows from how its book is one book"),
        "not_ready": ("off", "Polymarket refuses an order to a market that takes no orders yet with HTTP 400 and \"the "
                             "market is not yet ready to process new orders\" (docs.polymarket.com/resources/error-codes). "
                             "From when a market takes orders is not published, so this is off as it comes. \"book\": from "
                             "the market's first recorded book. A number: from this many seconds after its window's start "
                             "(-3600: from an hour before it; 2: from two seconds into it). sim_look.py --ready prints, "
                             "for your recorded days, when each market's first book and first trade came"),
    },
    "outages": {
        "plan": ([], "outages at times you name: a list of [when, how long, kind], e.g. [[\"2026-12-14T06:00:00\", "
                     "\"2h13m\", \"all\"], [\"2026-12-14T08:13:00\", 300, \"post_only\"]] (sim_run.py --outage "
                     "2026-12-14T06:00=2h13m=all, as often as needed). when is UTC; how long is seconds or words. Kinds: "
                     "engine (the matching engine restarts: orders and cancels get HTTP 425, and for post_only_s after it "
                     "only post-only orders and cancels are taken), post_only (that mode by itself), cancel_only (new "
                     "orders 503, cancels taken), disabled (orders and cancels 503), orders (the order address is down: "
                     "orders_as), rest (Polymarket's reads fail), book_feed / price_feed / binance (those sockets are "
                     "dropped and cannot be opened again until it is over), book_stall / price_stall / binance_stall "
                     "(the sockets stay open and go quiet: nothing comes on them again, and a new one cannot be opened "
                     "until it is over), relayer (redeems fail), all (all of Polymarket: orders, reads, its sockets, the "
                     "relayer), hl (2.0: all of Hyperliquid: requests and actions get 502, its sockets are dropped), "
                     "hl_feed / hl_stall (Hyperliquid's sockets dropped / gone quiet), node (2.4: the Polygon node your bot "
                     "reads the chain through), stream_feed / stream_stall (2.4: Polymarket's price stream alone: your bot "
                     "has its own strike and no 60-second average until it is back), live_feed / live_stall (2.4: "
                     "Polymarket's live-data socket alone; price_feed and price_stall take both price sockets at once)"),
        "per_week": ({}, "random outages: how many of each kind in a week on average, e.g. {\"book_feed\" = 3, \"engine\" = "
                         "1}. When each falls and how long it lasts is drawn from run.seed, so a run repeats. Empty as it "
                         "comes: how often Polymarket is down is yours to say (your bot's own log has it)"),
        "seconds": ({"engine": 90.0, "post_only": 120.0, "cancel_only": 300.0, "disabled": 300.0, "orders": 30.0, "rest": 30.0,
                     "book_feed": 20.0, "price_feed": 20.0, "binance": 10.0, "book_stall": 60.0, "price_stall": 60.0,
                     "binance_stall": 60.0, "relayer": 120.0, "all": 60.0, "hl": 60.0, "hl_feed": 20.0, "hl_stall": 60.0,
                     "node": 30.0, "stream_feed": 20.0, "stream_stall": 60.0, "live_feed": 20.0, "live_stall": 60.0},
                    "how long a random outage of each kind lasts, in seconds (each one is drawn between half and one and a "
                    "half times this)"),
        "post_only_s": (120.0, "after an engine restart Polymarket takes only post-only orders and cancels for this long "
                               "(two minutes by its documentation); other orders get 503 with code post_only_mode"),
        "orders_as": ("502", "what an order meets while the order address is down (kind orders, all): \"502\" (an error "
                             "page comes back), \"refused\" (the connection fails at once) or \"timeout\" (no answer: the "
                             "bot waits out its own timeout)"),
    },
    "rate_limits": {
        "limits": ({"order": [[5000, 10], [120000, 600]], "cancel": [[5000, 10], [120000, 600]], "book": [[1500, 10]],
                    "price": [[1500, 10]], "midpoint": [[1500, 10]], "books": [[500, 10]], "prices": [[500, 10]],
                    "midpoints": [[500, 10]], "ledger": [[900, 10]], "data_orders": [[500, 10]], "data_trades": [[500, 10]],
                    "notifications": [[125, 10]], "balance": [[200, 10]], "balance_update": [[50, 10]], "clob": [[9000, 10]],
                    "gamma_markets": [[300, 10]], "gamma_events": [[500, 10]], "gamma_lists": [[900, 10]], "gamma": [[4000, 10]],
                    "data_api_trades": [[200, 10]], "data_api": [[1000, 10]], "relayer": [[25, 60]], "general": [[15000, 10]]},
                   "the limits Cloudflare keeps for Polymarket, by the sender's address, as Polymarket's documentation "
                   "gives them (docs.polymarket.com/api-reference/rate-limits, read 2026-12-16; they have been raised "
                   "before, so read the page): for each group a list of [requests, seconds] windows that slide. order: "
                   "POST /order. cancel: DELETE /order. book, price, midpoint, books, prices, midpoints: those addresses. "
                   "ledger: reading an order or the trade list. data_orders, data_trades, notifications, balance, "
                   "balance_update: those. clob: everything at clob.polymarket.com together. gamma_markets, gamma_events: "
                   "/markets and /events at gamma-api; gamma_lists: the two together; gamma: everything there. "
                   "data_api_trades, data_api: /trades and everything at data-api. relayer: a redeem. general: "
                   "everything at Polymarket. A group you name gets your numbers, the others keep theirs; [] takes a "
                   "limit away"),
        "over": ("throttle", "what a request over one of those limits meets: \"throttle\" (it is held back until the window has "
                             "room and then let in: the documentation says such requests are delayed or queued, not "
                             "refused) or \"429\" (refused with Too Many Requests)"),
        "throttle_max_s": (10.0, "a request that would be held back longer than this is refused with 429 instead. How long "
                                 "Cloudflare queues is not published: this number is a choice"),
        "signer_orders_per_s": (40.0, "the bucket each signer has for orders: tokens a second (one order takes one). As it "
                                      "comes the Standard tier's, 40 a second and 60 at once "
                                      "(docs.polymarket.com/api-reference/trading-rate-limits; GET /v1/user/rate-limit-tier "
                                      "says yours: Gold is 400 and 600). An order over it is answered 429. 0: not counted"),
        "signer_order_burst": (60.0, "... and how many tokens that bucket holds when full"),
        "signer_cancels_per_s": (80.0, "the same for cancels: the Standard tier's 80 a second"),
        "signer_cancel_burst": (120.0, "... and 120 at once"),
    },
    "proxy": {
        "use": ("bot", "which connections go through a proxy: \"bot\" (those the bot itself sends through one: it reads "
                       "HTTPS_PROXY / HTTP_PROXY / ALL_PROXY from the environment, so set the same variable in the shell "
                       "that runs the simulator; nothing is ever sent to it), \"all\" or \"none\""),
        "only": ([], "... and of those only the addresses with one of these words in them, e.g. [\"polymarket\"]. Empty: "
                     "every one"),
        "orders": (True, "the order sender goes through the proxy too when the others do (rust_clob reads the same "
                         "environment)"),
        "out_ms": (0.0, "extra time a request takes on its way out through the proxy, ms. 0 as it comes: the delays in "
                        "[latency] were measured on your server, with its proxy if it has one, so they hold it already; "
                        "this is for trying a slower or faster proxy than that"),
        "back_ms": (0.0, "... and its answer on the way back"),
        "sd_ms": (0.0, "spread of each proxy leg (never below a third of the leg)"),
        "feed_ms": (0.0, "every message of a socket that goes through the proxy arrives this much later"),
        "connect_ms": (0.0, "extra time to open a socket through the proxy"),
        "fail_rate": (0.0, "share of proxied requests the proxy loses (a read gets a 502 from the proxy; an order never "
                           "reaches Polymarket and the sender reports a failed connection)"),
        "drops_per_day": (0.0, "how often a day the proxy drops each socket that goes through it (the bot reconnects)"),
    },
    "chain": {
        "states": ("nex", "the statuses a trade goes through in the trade list. \"nex\": as Polymarket's exchange since 14 "
                          "December 2026 (NEX): MATCHED, then CONFIRMED; FAILED when its transaction failed, which a later "
                          "CONFIRMED can follow; an order's answer carries tradeIDs and no transaction hashes. \"clob\": as "
                          "before that day: MATCHED, MINED, CONFIRMED; RETRYING; FAILED"),
        "mine_s": ([2.0, 8.0], "a matched trade is mined into the chain this long after the match (drawn in this range; "
                               "as it comes the range of exchange.redeem_s, the same chain and the same relayer). Until "
                               "then the trade list says MATCHED and the balance Polymarket reports has not moved"),
        "confirm_s": ([20.0, 40.0], "... and is CONFIRMED this long after it was mined. Not published by Polymarket and "
                                    "not measured; nothing in the bot waits for it"),
        "wallet_at": ("match", "when a trade's dollars show in the balance the bot reads from Polymarket, and its shares "
                               "can be sold: \"match\" (at once: the exchange keeps its own books, which is what NEX's "
                               "documentation describes without saying it in so many words) or \"mined\" (when the trade "
                               "is on the chain, mine_s later: what was reported of the exchange before NEX, where a sell "
                               "sent seconds after its buy was refused for not enough balance). What a buy may spend is "
                               "counted at once either way"),
        "retry_rate": (0.0, "share of trades whose first transaction fails and is sent again (RETRYING, then mined "
                            "retry_s later). 0 as it comes: your own trade history says how often"),
        "retry_s": ([5.0, 30.0], "how much later a retried trade is mined (drawn in this range)"),
        "fail_rate": (0.0, "share of trades that fail on the chain for good (RETRYING, then FAILED): the shares never "
                           "arrive and the dollars never leave, though the order was answered as matched"),
        "redeem_fail_rate": (0.0, "share of redeems the relayer fails (the bot's own retries take over)"),
        "gas_usd": (0.0, "what one transaction the bot pays for itself costs, in dollars of POL (a redeem through "
                         "Polymarket's relayer costs nothing: 0). It is added up in the summary, not taken from the dollar "
                         "balance"),
        "approve_s": (0.0, "the wallet's approvals are on the chain this long after the run begins; until then every order "
                           "is refused for not enough balance / allowance. 0: they are there already, as for any wallet "
                           "that has traded"),
        "slow": ([], "the chain being slow: a list of [when, seconds, times], e.g. [[\"2026-12-09T14:00:00\", 600, 5]]: in "
                     "those ten minutes every trade is mined, retried and confirmed, and every redeem paid, five times "
                     "later than it would be"),
    },
    "pieces": {
        "makers_per_level": (1, "how many resting orders stand behind one recorded price (the book is recorded by price, "
                                "not by order). 1 as it comes: one maker per price taken"),
        "bucket_makers": (0, "a taker order filled against more resting orders than this is split into several trade "
                             "records (bucket_index 0, 1, ...), each settled by a transaction of its own. 0 as it comes: "
                             "never split. Polymarket does not publish the number"),
        "gap_ms": (0.0, "each further piece shows in the trade list this much later than the one before"),
        "work_limit": (0, "an order that would match more resting orders than this is refused (\"order exceeded the "
                          "matching work limit\", an answer NEX has). 0: no limit. Polymarket does not publish the number"),
    },
    "reaction": {
        "footprint": (True, "the book the bot is sent holds its own orders: what they took is gone from it (for as long "
                            "as the exchange itself keeps it gone: exchange.impact, impact_forget_s), an order of its own "
                            "that rests is in it, and its own trades are sent as trades, as Polymarket's feed does"),
        "pull_share": (0.0, "makers pulling back: after an order of yours takes from a side of a book, this share of the "
                            "size from the first price it took to pull_cents beyond the last is gone for pull_s seconds "
                            "(for your next orders, and in the book the bot is sent). 0 as it comes: the recording "
                            "cannot say what they would have done after your order; sim_look.py --after-trades measures "
                            "what they did after trades like yours"),
        "pull_cents": (2.0, "... how many cents beyond the last price you took"),
        "pull_s": (5.0, "... and for how long"),
        "pull_cents_per_100usd": (0.0, "(2.1) a larger order moves the quotes further: the pull reaches this many cents further for "
                                       "every $100 your order took (on top of pull_cents). 0: the reach does not depend on size"),
        "pull_max_cents": (10.0, "(2.1) ... and never further than this many cents beyond the last price you took"),
        "pull_keep_share": (0.0, "(2.1) a move that lasts: when pull_s is over, this share of the size stays gone for pull_keep_s "
                                 "more (0: all of it comes back after pull_s)"),
        "pull_keep_s": (60.0, "(2.1) ... for this many seconds after pull_s"),
        "undercut_share": (0.0, "(2.1) others stepping in front of an order of yours that rests: this share of the selling (or "
                                "buying) that the recording says reached your price goes to them, not to you. 0 as it comes: the "
                                "recording cannot say who would have stepped ahead of an order that was not there"),
        "undercut_after_s": (2.0, "(2.1) ... once your order has rested this long (they have to see it first)"),
        "others": ("builtin", "(2.4) who the other traders are: the model that is asked what they do after an order of yours "
                              "takes from a book, and how much of what reaches an order of yours that rests goes to them first "
                              "(tog_sim/others.py). builtin: the rules of the settings above (pull_share ... undercut_after_s). "
                              "none: nobody reacts. A file of your own: \"my_others.py\" (its class Others; "
                              "\"my_others.py:Name\" another class of it); examples/others/size_aware.py is one to start from. "
                              "The simulator's exchange and the sweep's exact lane ask the same class the same questions, so a "
                              "run and its replay stay equal whatever the model says"),
        "args": ({}, "(2.4) your own model's settings ([reaction.args] in a settings file, or --set 'reaction.args={\"name\": value}'): "
                     "the model gets them as self.args"),
    },
    "chainlink": {
        "socket": ("auto", "(2.4) the bot's websocket to a Polygon node, over which it reads Chainlink's BTC/USD answer from the "
                           "chain (its chainlink.polygon_wss_url; over HTTP its chainlink.polygon_rpc_url). auto: the run's "
                           "copy of the bot's config gets a made-up address wherever yours has one (no address of yours is "
                           "kept or written anywhere: the record says only that there was one), an entry yours leaves empty "
                           "stays empty, and an entry yours does not have at all is left to the bot's own code (which then "
                           "connects to a public node: the simulator answers for that address too). on: the made-up "
                           "address always. off: both entries empty, the bot has no chain socket (as every run up to 2.3)"),
        "source": ("auto", "where the feed's answers come from. data: <prepared data>/chain/<symbol>_rounds.csv, the rounds "
                           "as the chain has them (sim_chain.py download). model: the feed's own rules over the "
                           "settlement-price recording (the next five settings). auto: the file when it covers the run, "
                           "else the model"),
        "deviation_pct": (0.1, "model: a new answer is due when the price is this many percent away from the last answer. "
                               "0.1 is what Chainlink's page for BTC / USD on Polygon said on 21 Dec 2026 "
                               "(https://data.chain.link/feeds/polygon/mainnet/btc-usd)"),
        "heartbeat_s": (27.0, "model: ... or this long after the last answer's block. 27 s is that feed's heartbeat as "
                              "https://matrixed.link/blog/chainlink-data-feeds-by-the-numbers read it from Chainlink's own "
                              "tables on 7 Nov 2026"),
        "write_s": (6.0, "model: an answer that is due is on the chain this much later, at the next block. 6 s is what is "
                         "left of the 33 s that page saw between two updates of this feed after its 27 s heartbeat: one "
                         "measurement, not a published number (sim_chain.py compare sets it from your own rounds)"),
        "write_spread_s": (0.0, "model: up to this much more, drawn for each answer (how long a write takes differs). 0: "
                                "every write takes write_s"),
        "block_s": (2.0, "Polygon's time between blocks: an answer's time on the chain is a multiple of it"),
        "seen_ms": (400.0, "a node hands out a block this long after the block's own time stamp (the block has to reach "
                           "it): the answer a call gets and the moment a log is sent go by it. Not measured: yours to set"),
        "answer_ms": (60.0, "a call the bot sends on the chain socket takes effect at the node this much later and its "
                            "answer is back then (there and back to the node, and the node's own work). Not measured: "
                            "your node's own round trip belongs here"),
        "logs_from": ("aggregator", "whose address the AnswerUpdated logs carry. aggregator (as on the chain): the "
                                    "contract behind the address the bot reads; the bot's filter, which names the address "
                                    "it reads, gets none. proxy: the address the bot reads, so a filter on it does"),
        "decimals": (8, "the feed's decimals() (BTC / USD: 8)"),
        "hosts": (["polygon", "alchemy", "matic", "ankr.com", "1rpc.io", "llamarpc", "publicnode", "drpc.org", "infura",
                   "quiknode", "quicknode", "chainstack", "sim.invalid"],
                  "an address with one of these texts in it is a Polygon node: its websocket and its JSON-RPC over HTTP are "
                  "answered from the feed above"),
        "http": (True, "JSON-RPC over HTTP to such an address is answered from the feed too (the bot's start-up read of the "
                       "price when no socket has given it one). false: the answer of every run up to 2.3, an error saying "
                       "the simulator has no chain"),
    },
    "candles": {
        "phase": ("clock", "where Binance's regular candle pushes sit. clock: on the clock, every feeds.kline_every_s seconds "
                           "counted from midnight UTC plus phase_ms, so the same moment gets the same candles in any run and "
                           "in the catalogue (sim_state.py). run: counted from where this run's replay starts (how it was up "
                           "to 1.8; the same thing when a run starts on a whole push)"),
        "phase_ms": (0.0, "with phase = clock: the pushes sit this many ms after the clock's own multiples (sim_klines.py "
                          "measure prints it from a recording of the real stream)"),
        "close_on": ("push", "when the bot is told a candle has closed (the message with x true). push: at the first regular "
                             "push after a trade of the next candle arrived, or a second after its time was up when none "
                             "did (as it comes). trade: the moment the next candle's first trade arrives, without waiting "
                             "for the push"),
        "close_ms": (0.0, "a closed candle is never announced sooner than this long after its time was up. While it is held "
                          "back the next candle's first message waits too, so the bot gets them in Binance's order"),
        "fields": ("full", "full: a candle message has every field of Binance's own (trades n, quote volume q, takers' buys V "
                           "and Q, first and last trade id f and L). bot: only the ten sent up to 1.8 (the ones your bot reads)"),
        "warm": (True, "(2.4) when a run starts, the candles in the making already hold the trades that reached Binance before "
                       "that moment (the last ten minutes of the recording are run through the candle maker first, pushes "
                       "and all, with nobody listening), as Binance's own do. false: they start empty, as up to 2.3: the "
                       "run's first one-minute and five-minute candle then hold only the trades from the start on, and a "
                       "trade that belongs to the minute before can close that minute again with a candle made of it alone"),
    },
    "state": {
        "families": ([], "the feature families a plug-in's info.features() works out, e.g. [\"price\", \"vol\", \"dirvol\"]. "
                         "Empty: every family (python sim_state.py list has them all). Fewer is faster: all of them "
                         "take about 5 ms of real time a call, which costs nothing on the simulated clock"),
        "states": ("", "a states file made by sim_state.py fit: a plug-in's info.market_state() names the state the "
                       "market is in by it. Empty: none"),
        "ext": ("", "an outside-series file (ext.toml: sentiment, social media, anything with a time column): plug-ins get "
                    "each series as it was known at the simulated moment. Empty: none"),
        "plugins": ([], "feature files of your own, added to info.features() (examples/my_features.py)"),
        "tf": (0, "the timeframe whose window the window, book and prior families describe. 0: the bot's own"),
        "lags": ("", "(2.0) columns info.features() also gives as they stood earlier: \"ret_5m:15m,x_mood:1h+4h\", or a .json "
                     "written by sim_state.py lag / lagfind / report --save. The column ret_5m__15m_ago is ret_5m as known 15 "
                     "minutes before. Empty: none (the lag is an option: nothing assumes one)"),
    },
    "hl": {
        "feed": (True, "Hyperliquid's API is answered inside a run (POST /info and the WebSocket at api.hyperliquid.xyz), from the "
                       "prepared Hyperliquid data (<data>/hl: sim_hl.py puts it there). With no such data in the folder nothing "
                       "changes: a run is exactly as it was before 2.0"),
        "data": ("", "the folder whose hl/ holds the Hyperliquid data. Empty: the run's own data folder"),
        "coins": ([], "only these coins (BTC, ETH, xyz:NVDA, #10 ...). Empty: every coin the data has"),
        "feed_ms": (0.0, "every Hyperliquid message reaches the bot this many ms after its recorded arrival. 0 for a "
                         "recording made on the bot's own machine; for vendor files with no arrival times of their own, "
                         "what you measure (sim_hl.py late on a recording of yours)"),
        "jitter_ms": (0.0, "a random extra 0..this many ms on each message (seeded: a run repeats)"),
        "rest_lag_ms": (0.0, "an /info answer shows Hyperliquid as it stood this many ms before the request reached it"),
        "book_levels": (20, "levels a side in a book message and an l2Book answer (Hyperliquid sends up to 20)"),
        "allmids_ms": (1000.0, "the allMids subscription is sent this often. Hyperliquid's own pace is not in its "
                               "documents: a recording shows it. 0: only once, on subscribing"),
        "trades_snapshot": (False, "a new trades subscription is first sent the last few trades (a recording shows "
                                   "whether Hyperliquid does this for you)"),
        "idle_close_s": (60.0, "a socket Hyperliquid has sent nothing to for this long is closed by it, as its documents "
                               "say (a bot that listens to a quiet coin must ping). 0: never"),
        "rest_weight_per_min": (1200.0, "Hyperliquid's request limit by address: this much weight a minute (an l2Book, "
                                        "allMids, clearinghouseState or orderStatus request weighs 2, other /info requests "
                                        "20, an action 1). Over it: HTTP 429. 0: not counted"),
        "own_orders_in_book": (True, "the book the bot is sent (and reads by /info) shows what its own orders took and where "
                                     "they rest, as the real book would. false: the recorded book untouched"),
    },
    "hl_venue": {
        "trade": (True, "orders can be sent to the simulated Hyperliquid (POST /exchange, and \"post\" over the "
                        "WebSocket). false: every action is answered with an error saying the venue is off"),
        "start_usd": (1000.0, "the dollars in the Hyperliquid account at the run's first moment"),
        "leverage": (20, "the leverage of a coin until the bot sets one (updateLeverage); never above the coin's top leverage"),
        "net_out_ms": (115.0, "your server to Hyperliquid's API, one way. As it comes: about London to Tokyo. Measure "
                              "yours: python sim_hl.py ping"),
        "net_back_ms": (115.0, "the answer's way back"),
        "net_sd_ms": (12.0, "how much each of the two varies (seeded)"),
        "commit_ms": (200.0, "from an action reaching Hyperliquid to its block being committed, the typical time. "
                             "Hyperliquid's documents give 0.2 s end to end as the median for a client next to its "
                             "validators; outside measurements have been several times that. Calibrate from your own "
                             "bot's logs (the time between sending an order and its answer, less the two network legs)"),
        "commit_p99_ms": (900.0, "... and the time 99 in 100 actions stay under (its documents: 0.9 s). The order "
                                 "is matched at the END of this time, against the book as it is then"),
        "event_ms": (115.0, "an order update or a fill reaches the bot's user sockets this long after it happened"),
        "fail_rate": (0.0, "the share of actions that never reach Hyperliquid (the bot gets a connection error)"),
        "fee_taker": (0.00045, "the taker's fee on a perp fill's notional. As it comes: Hyperliquid's base tier (0.045%). "
                               "Yours: its /info userFees answer"),
        "fee_maker": (0.00015, "the maker's (base tier: 0.015%)"),
        "fee_spot_taker": (0.0007, "the taker's fee on spot and outcome coins (\"@...\", \"#...\"). Base spot tier: 0.07%"),
        "fee_spot_maker": (0.0004, "the maker's (0.04%)"),
        "min_order_usd": (10.0, "an order worth less is refused, as on Hyperliquid"),
        "sz_decimals": ({"BTC": 5, "ETH": 4, "SOL": 2}, "a coin's size decimals when no `meta` answer was imported for it "
                                                         "(the recorder saves one; sim_hl.py import reads it)"),
        "sz_decimals_default": (2, "... for a coin not named there"),
        "max_leverage": ({"BTC": 40, "ETH": 25, "SOL": 20}, "a coin's top leverage when no `meta` answer was imported. "
                                                            "Maintenance margin is half the initial margin at this leverage"),
        "max_leverage_default": (20, "... for a coin not named there"),
        "impact": (True, "what the bot's orders took stays gone from a price until the recorded book shows it refilled"),
        "impact_forget_s": (10.0, "... or until this long after the last take there (0: only when refilled)"),
        "take_share": (1.0, "the share of the recorded size at a price an order can take (0.5: half was someone else's first)"),
        "book_refine": (True, "trades recorded since the last book snapshot are taken out of that snapshot before an order "
                              "is matched against it (snapshots come about twice a second). false: the snapshot as it is"),
        "rest_fills": (True, "a resting order can be filled by the recorded trades. false: it rests and never fills"),
        "queue": ("behind", "where a resting order joins its price: \"behind\" the size recorded there, or at the \"front\""),
        "cross_fills": (True, "a resting order is filled when the recorded book comes through its price"),
        "rest_check_ms": (100.0, "how often resting orders, trigger orders and the margin are looked at"),
        "trigger_slippage": (0.10, "a triggered market order is sent this far through its trigger price, as on Hyperliquid (10%)"),
        "funding": (True, "funding is paid on the hour on open perp positions: size x oracle price x the recorded hourly rate"),
        "liquidation": (True, "an account under its maintenance margin is liquidated into the book; under two thirds of it "
                              "the backstop takes the positions at the mark price and the margin is lost"),
        "nonces": (True, "Hyperliquid's own rule for the number every action carries (a millisecond time): it must be inside "
                         "two days before and one day after the block's time, never used before, and above the smallest of "
                         "the 100 highest seen. A program whose clock is not the simulated one (sim_bot.py --clock own) "
                         "fails this, as it would live with a wrong clock. false: any number is taken"),
        "first_oid": (91000000000, "order and trade ids start after this number"),
        "user": ("", "the address the account answers as. Empty: a made-up one (no wallet is behind it)"),
    },
    "cycles": {
        "enabled": (False, "compound to a peak, withdraw, start again (applied to the paper balance and the simulated wallet)"),
        "start": (100.0, "a cycle starts with this much"),
        "peak_x": (2.0, "withdraw when the balance plus open bets reaches start x this"),
        "floor_x": (0.10, "a cycle is blown when the balance plus open bets falls under start x this: a new one starts"),
        "check_s": (30.0, "looked at this often, in simulated seconds"),
    },
    "connections": {
        "binance_streams": (1024, "(2.1) limits on the bot's sockets, as each service documents them (tog_sim/world.py Connections; "
                                  "the part: connections). Binance: streams one connection may carry; a subscribe past it is refused"),
        "binance_msgs_per_s": (5.0, "Binance: frames the BOT may send a second on one connection (subscribe, unsubscribe, ping, pong); "
                                    "past it Binance closes the connection. 0: no limit"),
        "binance_new_per_5min": (300, "Binance: new connections in any five minutes from one address; past it a new one is refused "
                                      "(HTTP 429). 0: no limit"),
        "binance_life_h": (24.0, "Binance: a connection lives this many hours, then Binance closes it (the bot has to connect again). "
                                 "0: for ever"),
        "binance_shutdown_notice_s": (0.0, "(2.4) Binance's serverShutdown event: this many seconds before an outage of the plan "
                                            "that closes Binance's sockets ([outages] kind \"binance\"), every Binance socket that is "
                                            "open is sent it: {\"e\": \"serverShutdown\", \"E\": the time} on a raw stream, inside "
                                            "{\"stream\": \"!serverShutdown\", \"data\": ...} on a combined one, as Binance's documents "
                                            "have it for a server that is about to shut down "
                                            "(https://developers.binance.com/docs/binance-spot-api-docs/testnet/web-socket-streams). Its "
                                            "test network's change log says the event comes 10 minutes before the disconnection "
                                            "(https://developers.binance.com/en/dev-docs/products/spot/testnet/CHANGELOG): 600. 0 as it "
                                            "comes: the outage is a failure nobody announced. A socket that has gone silent "
                                            "(binance_stall) is sent nothing"),
        "binance_ping_s": (20.0, "(2.4) Binance sends a ping frame on every connection this often (its own words: every 20 "
                                 "seconds). The bot's socket library answers it when the bot READS the socket (aiohttp: inside "
                                 "receive()). 0: no pings"),
        "binance_pong_s": (60.0, "(2.4) Binance closes a connection that has not answered a ping for this long (its words: no "
                                 "pong within a minute). A bot that hangs, or stops reading a socket, loses it this way (the "
                                 "close code, 1008, is the simulator's: Binance names none). 0: never"),
        "stream_waits": ("seed", "(2.4) where the random part of your bot's price-stream client's waits comes from. After it loses its "
                                 "socket, bot/polybolt.py waits its back-off plus a random extra of up to the same again before "
                                 "each try, drawn from Python's own random numbers. seed: drawn from run.seed and the number of the "
                                 "loss (the first loss, the second, ...): the same run gives the same waits whatever else drew "
                                 "random numbers, and a sweep on its own draws the very same ones (tog_sim/hearing.py from_plan), "
                                 "so it is back on the stream at the same moment as a run. bot: Python's own random numbers as "
                                 "your bot draws them, as up to 2.3 (a run still repeats: they are seeded from run.seed; a sweep "
                                 "on its own is then back a little earlier or later than the run)"),
        "live_ping_s": (25.0, "(2.4) Polymarket's price stream (ws-live-v2) pings every connection this often (its words: every "
                              "25 seconds). A ping is a frame: a wait for the next frame starts again with it "
                              "(ws.receive(timeout=...)). 0: no pings"),
        "live_pongs_missed": (2, "(2.4) the price stream closes a connection that missed this many pongs in a row, with code "
                                 "4002 (its words: two missed pongs). 0: never"),
        "text_pong": (["book", "user"], "(2.4) the sockets whose far end answers the TEXT frame PING with the text frame PONG. "
                                        "Polymarket's market and user channels do (its words: send PING every 10 seconds, the "
                                        "server responds with PONG). Its older live-data socket (rtds) is to be sent PING every "
                                        "5 seconds and its pages name no answer: add \"rtds\" to run with one. A PONG is a "
                                        "frame like any other: it costs the bot think.pong_us and sets its heartbeat back"),
        "polymarket_idle_s": (0.0, "Polymarket's book and user sockets: a connection the bot sends nothing on for this long is closed. "
                                   "Polymarket gives no number (its words: send a PING every 10 seconds, and something at least once a "
                                   "minute), so as it comes this is off; 120 tries a bot that never pings"),
        "polymarket_beta_market": (50, "Polymarket's /beta/ws/market: connections open at once from one address"),
        "polymarket_beta_user": (20, "Polymarket's /beta/ws/user: connections open at once from one address"),
        "live_subs": (64, "Polymarket's live-data socket: subscriptions one connection may hold; one more gets an error and the "
                          "connection is closed (code 4008)"),
        "live_frames_per_s": (20.0, "Polymarket's live-data socket: subscribe / unsubscribe frames a second on one connection; past "
                                    "it: an error, then closed (4008). 0: no limit"),
        "live_frame_kb": (64.0, "Polymarket's live-data socket: the largest frame the bot may send, kB; a larger one: closed (4008)"),
        "hl_open": (10, "Hyperliquid: sockets open at once from one address; one more is refused"),
        "hl_new_per_min": (30, "Hyperliquid: new connections a minute from one address; past it a new one is refused. 0: no limit"),
        "hl_subs": (1000, "Hyperliquid: subscriptions over all the address's sockets; one more gets an error answer"),
        "hl_msgs_per_min": (2000.0, "Hyperliquid: frames the bot may send a minute over all its sockets; past it the socket is closed. "
                                    "0: no limit"),
        "others_open": ({}, "sockets OTHER programs on the same address already hold, by service: {hyperliquid = 6, "
                            "polymarket_beta_market = 10}. Several bots behind one address share its allowance; each simulator run "
                            "is one program, so the others are said here"),
    },
    "withdrawals": {
        "enabled": (False, "(2.1) the hand at the wallet (tog_sim/withdraw.py): a person who takes money out and puts money in. The bot "
                           "itself never moves money: it alerts (Telegram) and, with Balance Limits, pauses. Money that leaves is seen "
                           "by everything in the bot that measures its balance (the halt's drawdown, the Daily Stop-Loss, a day stop). "
                           "Off: nobody touches the wallet ([cycles] is the older quick stand-in and works without this)"),
        "plan": ([], "moves at set moments, as often as needed: \"2026-05-02T07:30=out:250\" (take $250 out), \"...=out:25%\" (a "
                     "quarter of the dollars in the wallet when the transfer goes through), \"...=to:1000\" (out, down to $1,000 left), "
                     "\"...=all\" (everything but min_left_usd), \"...=in:500\" (put $500 in). Times are UTC"),
        "at_usd": (0.0, "the person's own rule: when the wallet's worth (dollars plus open bets) reaches this, money is taken out down to "
                        "to_usd. 0: no such rule. It acts once, and again after the worth has been under it"),
        "to_usd": (0.0, "what is left in the wallet when the at_usd rule, the bot's alert or the bot's pause makes the person withdraw"),
        "on_alert": (False, "the person withdraws (down to to_usd) when the bot sends an alert on Telegram whose text holds one of "
                            "alert_words (needs bot.telegram = true, and the bot's own alert set: telegram.trigger_balance, or a "
                            "Balance Limits limit with its alert on)"),
        "alert_words": (["Balance Target Reached", "limit"], "an alert counts when its text holds one of these (any letter case); an "
                                                              "empty list: every message the bot sends counts"),
        "on_pause": (False, "the person withdraws (down to to_usd) when the bot stops trading by itself (a Balance Limits pause)"),
        "below_usd": (0.0, "a top-up: when the wallet's worth falls under this, money is put in up to topup_to_usd. 0: never"),
        "topup_to_usd": (0.0, "... the worth after a top-up"),
        "react_s": (600.0, "how long the person takes from the trigger to asking for the transfer, simulated seconds (a plan's moves: none)"),
        "react_sd_s": (0.0, "... and how much that varies from one time to the next (a bell curve's width; the run's seed decides)"),
        "wait_open": (True, "money is asked for only when no live bet is open and every win is paid (the person waits for the window). "
                            "Shares that lost are nothing to wait for. false: at once, and only the free dollars can go"),
        "claim": (False, "before asking, the person presses Claim for every win that waits in the wallet (the redeem the bot could ask "
                         "for, asked by hand: paid exchange.redeem_s later). As it comes Polymarket pays a win by itself "
                         "(exchange.auto_redeem) and nobody needs to. With exchange.auto_redeem off and a bot that never redeems, "
                         "set this, or a person who waits for open bets waits to the run's end"),
        "confirm_s": ([20.0, 90.0], "from asking until the dollars are out of (or in) the wallet as Polymarket reports it: between these "
                                    "two, drawn each time. The bot sees it at its next real read of the balance"),
        "via": ("direct", "how a transfer goes. \"direct\": it takes confirm_s and fails with fail_rate, as this section says. \"chain\": "
                          "it is a transaction on the chain like a trade's, through Polymarket's relayer: it cannot be asked for while the "
                          "relayer is out ([outages], kind relayer; the person looks again every check_s), the dollars move when it is "
                          "mined (chain.mine_s, longer in a chain.slow stretch), with chain_retry_rate its first transaction fails and "
                          "it is mined chain.retry_s later, with fail_rate it fails for good (the person sees that chain.retry_s after "
                          "the first try and asks again retry_s later), and it costs chain.gas_usd"),
        "chain_retry_rate": (0.0, "via = \"chain\": the share of transfers whose first transaction fails and is sent again by the "
                                  "relayer (mined chain.retry_s later)"),
        "fail_rate": (0.0, "the share of transfers that fail: nothing moves, and it is asked again retry_s later"),
        "retry_s": (120.0, "... how long until the person tries again"),
        "tries": (3, "... and how many times in all before giving up"),
        "fee_usd": (0.0, "a flat cost of one withdrawal, taken from the wallet on top of the amount"),
        "min_left_usd": (0.0, "a withdrawal never leaves less than this in the wallet"),
        "restart_s": (-1.0, "after a move has landed, START is pressed this many seconds later if the bot is stopped (a Balance Limits "
                            "pause stays until someone presses START). -1: nobody presses it"),
        "reset_halt": (False, "after a move has landed, Reset Active Halt is pressed (the bot's own /api/halt/reset): the halt starts "
                              "again from the new balance, and the Daily Stop-Loss gets a fresh start-of-day balance. false: nobody "
                              "presses it, and the bot's halt takes the withdrawal for a loss"),
        "reset_s": (30.0, "... this many seconds after the move landed. The bot reads its balance from Polymarket every 15 s: a Reset "
                          "pressed before it has read the new balance starts the stop-loss from the OLD balance, and the next read "
                          "trips it all the same (try 5 to see it)"),
        "paper": ("none", "\"none\": the paper balance is left alone (it is the bot's own count, not money). \"same\": it is moved by "
                          "the same dollars, as [cycles] does"),
        "check_s": (5.0, "how often the person looks, simulated seconds"),
    },
    "parts": {
        "door": (True, "orders can be refused at the door: not enough balance, under the minimum size, a post-only order "
                       "that would cross, a closed market. off: every order is let in"),
        "trip": (True, "an order's trip to Polymarket and its answer's trip back take time (net_out_ms, front_ms, "
                       "net_back_ms). off: no time"),
        "hold": (True, "an order that can match is held first (taker_hold_ms). off: no hold"),
        "wait": (True, "after the hold an order waits inside Polymarket (wait_model). off: no wait"),
        "moving_book": (True, "an order is matched against the book as it is when its turn comes. off: against the book as "
                              "it was when the bot sent it, which is the fill paper assumes"),
        "sizes": (True, "an order can take only the size recorded at each price, so a larger one walks up the book. off: any "
                        "size at the best price inside its limit"),
        "impact": (True, "what your own orders took stays gone for your next ones (impact). off: every order sees the "
                         "recorded book untouched"),
        "fees": (True, "takers pay the fee (fee_schedule). off: no fee"),
        "rest_fills": (True, "an order resting on the book can be filled (queue_model, cross_fills). off: it rests and "
                             "never fills"),
        "expiry": (True, "resting orders are taken down at their expiry and when their market closes (expire_cancel)"),
        "failures": (True, "fail_rate and timeout_rate apply. off: no order and no answer is lost"),
        "reads": (True, "reads and cancels take time and the trade list lags (rest_ms, cancel_ms, trade_list_lag_ms). "
                        "off: instant"),
        "results_wait": (True, "a market's result and a redeem's dollars take time to arrive (resolve_s, redeem_s, "
                               "auto_redeem_s). off: at once"),
        "thinking": (True, "the bot's own working time is counted ([think]). off: the bot takes no time to think"),
        "feed_delays": (True, "the feeds' own offsets apply (binance_ms, book_ms, oracle_ms, jitter_ms, rest_lag_ms). "
                              "off: every message arrives exactly as recorded"),
        "outages": (True, "the outages of [outages] happen (the plan's and the random ones): the matching engine restarts, "
                          "Polymarket refuses orders, a feed drops. off: none"),
        "rate_limits": (True, "Polymarket's request limits are counted and enforced ([rate_limits]). off: never a 429"),
        "proxy": (True, "connections the bot sends through a proxy take [proxy]'s extra time and can fail there. off: as "
                        "if there were no proxy"),
        "chain": (True, "a trade is matched first and settled on the chain later ([chain]): the balance Polymarket reports "
                        "moves when the trade is mined, the trade list says MATCHED / MINED / CONFIRMED, and a "
                        "transaction can be retried or fail. off: everything settles the instant it matches"),
        "pieces": (True, "a taker order that fills against many resting orders is several records in the trade list "
                         "([pieces]). off: always one record"),
        "reaction": (True, "the market answers your orders ([reaction]): the book the bot is sent shows what its own orders "
                           "took and where they rest, and makers can pull back after being hit. off: the bot is sent the "
                           "recorded book untouched"),
        "candles": (True, "Binance's candle messages as [candles] sets them: pushes on the clock, every field. off: as "
                          "they were up to 1.8 (pushes counted from the run's start, ten fields, no close_ms)"),
        "hl_feed": (True, "(2.0) Hyperliquid's API is answered from the prepared Hyperliquid data ([hl]). off: its addresses "
                          "get no answer, as before 2.0"),
        "hl_venue": (True, "(2.0) orders can be sent to the simulated Hyperliquid ([hl_venue]). off: every action is refused"),
        "withdrawals": (True, "(2.1) the hand at the wallet ([withdrawals], when enabled there): money out, money in, START and Reset "
                              "pressed. off: nobody touches the wallet"),
        "connections": (True, "(2.1) the services' limits on sockets ([connections]): how many, how fast, how long, how many frames. "
                              "off: no limit of any kind, as up to 2.0"),
    },
    "kits": {
        "use": ([], "(2.1) kits put into THIS RUN'S COPY of the bot before it starts, in this order (tog_sim/kits.py; the bot you gave "
                    "is not touched). The three that come with the simulator: \"daystop\" (the day stop 2.1), \"toggle_fix\" (the "
                    "toggle fixes 1.1), \"sizing\" (the sizing kit 10); or a kit of your own named under folder and installer. "
                    "A kit switches nothing on by itself: its switches are the bot's config.json, set here with bot.set lines "
                    "(--set bot.set.day_stop.enabled=true). On the command line: --kit daystop --kit sizing:core,size,switch"),
        "parts": ({}, "which parts of a kit go in, by kit: {sizing = [\"core\", \"size\", \"switch\"]}. A kit not named here gets what "
                      "its installer puts in when no part is named (daystop and toggle_fix: every part; sizing: its live-level parts). "
                      "python sim_run.py --kits lists every kit's parts. --set kits.parts.sizing=[\"core\",\"size\"]"),
        "folder": ({}, "where a kit is, by kit; one that comes with the simulator is in kits/<name> beside sim_run.py. Point a name "
                       "at another folder to use your own copy of a kit (one you changed), or a kit that is not one of the three"),
        "installer": ({}, "the installer's file inside the kit's folder, by kit, for a kit that is not one of the three. It is run as: "
                          "python <installer> --bot <the run's copy> <parts> <args>, then with --check; any kit made that way fits"),
        "args": ({}, "more words handed to a kit's installer after the parts, by kit: {daystop = [\"--keep-v1\"]}"),
        "check": (True, "after a kit is put in, its installer's --check must list every part asked for as in, or the run stops before "
                        "it starts. false: the run goes on with whatever went in (manifest.json says what did)"),
        "feeds_record": ("", "(2.4) the sizing kit's market feeds in a simulated run: the folder of its collector's own record "
                             "(logs/feeds/ in your bot's folder: signals_<day>.csv, kept while Feeds Record is on). The collector "
                             "is a program beside the bot that reads today's markets, so a simulated run has none; with a record "
                             "named here the simulator plays it back on the simulated clock into the snapshot file the bot's kit "
                             "reads (tog_sim/kitfeeds.py): at every write moment the record's last line by then. Empty: no "
                             "snapshot, as on a server whose collector is off (the kit's own rule for that decides: fr_dead). "
                             "The record's hours must be the hours you replay"),
        "feeds_phase_s": (0.0, "... the collector writes once a second: this far after every whole second (0 to 1). Your bot's kit "
                               "reads 0.05 s after every whole second"),
        "feeds_max_gap_s": (0.0, "... a hole in the record (the collector was down): when the record's last line is older than this "
                                 "nothing is written and the kit sees its snapshot grow old. 0: twice the record's own step plus a "
                                 "second (21 s for a line every 10 s)"),
    },
    "record": {
        "trades_csv": (True, "trades.csv: every bet, paper and live, in the columns the bot's own export has"),
        "orders_csv": (True, "orders.csv: every simulated order, with when it left, arrived, matched and was answered"),
        "fills_csv": (True, "fills.csv: every simulated fill"),
        "equity_csv": (True, "equity.csv: paper and wallet balance once a simulated minute"),
        "requests": (True, "requests.csv: every request the bot made that the simulator has no answer for"),
        "windows_csv": (True, "windows.csv: each window's market, result, and the state tags known at its start"),
        "decisions_csv": (False, "decisions.csv: what the bot's regular-bet decision (bot/engines.py decide_ev) was handed and "
                                 "what it answered, every time it ran. One row per look, so it is big: a busy day is millions "
                                 "of rows. It is how the sweep's inputs are compared with the bot's (gpu_referee.py --inputs)"),
        "decisions_every": (1, "with decisions_csv: every Nth look is written (an ENTER always is)"),
        "inputs_csv": (False, "inputs.csv: at each look of the bot's regular-bet decision, how old every input was: the last "
                              "Binance trade, best bid/ask, both books of the open window, the settlement price and the "
                              "1m and 5m candles (age by the sender's own stamp, and how long since it was handed over), "
                              "and which candle the bot held as forming and as last closed. One row per look, as "
                              "decisions.csv"),
        "inputs_every": (1, "with inputs_csv: every Nth look is written (an ENTER always is)"),
        "chain_csv": (False, "chain.csv: every trade record with its life on the chain (matched, mined, confirmed, sent again, "
                             "failed), its dollars and shares. Written without being asked when a trade failed, was sent "
                             "again or was split into several records ([chain], [pieces])"),
        "balance_csv": (False, "balance.csv: every time the bot asked for its wallet's balance: when, whether it really "
                               "asked Polymarket or took the answer it keeps for 15 seconds, and what it got. The bot sizes "
                               "its live stakes from this; the sweep's wallet is checked against it (gpu_check.py)"),
        "work_csv": (False, "work.csv: every stretch of work the bot did, as the simulator charged it to the clock ([think]): when "
                            "it began (unix seconds), the seconds charged, and what woke the bot (timer, binance, book, oracle, "
                            "kline ...). Anything due inside such a stretch happens at its end: a read's answer that is back "
                            "while the bot is busy is taken up a few hundred microseconds later. One row per stretch: a busy "
                            "day is millions of rows. The exact lane's checks replay a run with it (gpu_check.py)"),
        "feed_audit": (False, "(2.2) with feeds.changes_per = \"market\": after every book message the feed sends, are the two "
                              "books it has sent for that market mirrors of each other (one book, two views)? The run's "
                              "summary counts the moments looked at and those where they were not (clock: feed_audit). A check "
                              "of the feed itself: with your own orders shown in the book (reaction.footprint) both outcomes "
                              "must show them"),
        "bot_view": (True, "(2.2) bot_view.json: what the bot's own loader made of the config this run handed it: every "
                           "setting the loaded bot holds (its settings object, each block as its code reads it, the modules "
                           "that keep settings of their own), when the run began and when it ended, what moved in between, "
                           "the constants of its code the sweep knows, and what the bot printed while it loaded (a block of "
                           "the config it threw away is said there). Read by the replays and by sim_botview.py; no key, "
                           "password or address is in it"),
        "chainlink_csv": (True, "(2.4) chainlink.csv, in a run whose bot used a Polygon node: what the node sent it of the price "
                            "feed, one row each: when the far end sent it, call / call over http / log, the price, the "
                            "round. A row every 5 seconds for the 17 Dec bot"),
        "sockets_csv": (True, "sockets.csv: every socket the bot opened and what became of it: when it was opened, when the "
                              "price stream's channels were subscribed (its recent points go out with that), when the far end "
                              "stopped serving it and why (the bot closed it, an outage, stalled, the proxy, a limit), and every "
                              "connection the far end refused. A few rows a day unless something is out. The exact lane works "
                              "out from it what the bot heard of each feed (tog_sim/hearing.py)"),
        "feed_csv": (False, "(2.4) feed.csv: every message Polymarket's book feed handed the bot, one row each: when, the market, "
                            "the outcome, what it was (book: a whole book; change: the prices that changed; trade: a recorded "
                            "trade; own_trade: a trade of the bot's own, told as the feed tells any), why it came (row: a "
                            "recorded moment; sync: one of the bot's own orders had just changed that book, "
                            "reaction.footprint; asked: a socket asked for the book), and the best bid and ask of the book "
                            "the bot holds after it (a trade: its price and size). Tens of thousands of rows an hour"),
        "reads_csv": (False, "reads.csv: every read the bot's order client made of Polymarket and every cancel, and (2.2) every "
                             "request of the bot's own that a service answered (a market looked up by its slug is market:<slug>): what it asked "
                             "(order, trades, open_orders, cancel, balance), when it left, when Polymarket was looked at, when "
                             "the answer was back, and what it saw in short (an order's status and shares matched; how many "
                             "trade records and their shares). It shows why a copy counted what it counted: a fill the trade "
                             "list did not show yet is a row with fewer shares than the order's"),
    },
}

SECRET_WORDS = ("key", "secret", "pass", "token", "private", "mnemonic", "seed", "funder", "address", "wallet", "auth",
                "username", "password", "relayer", "alchemy", "bot_token", "subscriber", "rpc_url", "wss_url", "proxy", "chat",
                "user_id", "uid", "account", "email", "phone", "signer", "cookie", "session", "credential", "creds")


class SettingsError(Exception):
    pass


def defaults():
    return {sec: {k: copy.deepcopy(v[0]) for k, v in body.items()} for sec, body in DEFAULTS.items()}


def _same_kind(default, value):
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(default, (int, float)):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if isinstance(default, str):
        return isinstance(value, str)
    if isinstance(default, list):
        return isinstance(value, list)
    if isinstance(default, dict):
        return isinstance(value, dict)
    return True


def merge(base, new, where="settings"):
    for sec, body in (new or {}).items():
        if sec not in DEFAULTS:
            raise SettingsError(f"{where}: no section [{sec}] (sections: {', '.join(DEFAULTS)})")
        if not isinstance(body, dict):
            raise SettingsError(f"{where}: [{sec}] must hold settings")
        for k, v in body.items():
            if k not in DEFAULTS[sec]:
                raise SettingsError(f"{where}: [{sec}] has no setting '{k}' (it has: {', '.join(DEFAULTS[sec])})")
            d = DEFAULTS[sec][k][0]
            if sec == "run" and k in ("speed", "warmup_speed") and isinstance(v, str):
                v = parse_speed(v)                     # a pace said in words ("7d in 1h"): kept as its number
            if not _same_kind(d, v):
                raise SettingsError(f"{where}: {sec}.{k} = {v!r} is not the kind of value it takes (as it comes: {d!r})")
            if isinstance(d, dict) and k != "force":
                base[sec][k] = dict(base[sec][k], **v)
            elif isinstance(d, dict):
                base[sec][k] = dict(base[sec][k], **v)
            else:
                base[sec][k] = v
    return base


_UNITS = {"s": 1.0, "sec": 1.0, "secs": 1.0, "second": 1.0, "seconds": 1.0, "m": 60.0, "min": 60.0, "mins": 60.0, "minute": 60.0,
          "minutes": 60.0, "h": 3600.0, "hr": 3600.0, "hrs": 3600.0, "hour": 3600.0, "hours": 3600.0, "d": 86400.0, "day": 86400.0,
          "days": 86400.0, "w": 604800.0, "wk": 604800.0, "week": 604800.0, "weeks": 604800.0}
_SPEED_WORDS = {"real": 1.0, "realtime": 1.0, "real-time": 1.0, "real time": 1.0, "max": 0.0, "flat": 0.0, "flat out": 0.0,
                "fastest": 0.0, "as fast as it goes": 0.0}
SPEED_HELP = ('a speed is a number of times real time (1, 2, 60, 0.5; "24x"), two lengths of time ("1d in 1h", "7d in 1h", '
              '"1w/1h", "a day in an hour"), "real" (1) or "max" (0: the waiting takes no time)')


def parse_duration(text):
    """A length of time in words -> seconds: "90m", "1h", "7d", "1.5h", "1h30m", "2 weeks", "a day", "an hour", "45" (seconds)."""
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        if text <= 0:
            raise SettingsError(f"a length of time must be more than nothing (got {text})")
        return float(text)
    t = str(text).strip().lower()
    try:
        v = float(t)
    except ValueError:
        v = None
    if v is not None:
        if v <= 0:
            raise SettingsError(f"a length of time must be more than nothing (got {text})")
        return v
    total, at = 0.0, 0
    for m in re.finditer(r"\s*(\d+(?:\.\d+)?|an?|one|half an?|half a)\s*([a-z]+)\s*", t):
        if m.start() != at or m.group(2) not in _UNITS:
            break
        n = m.group(1)
        total += (0.5 if n.startswith("half") else 1.0 if n in ("a", "an", "one") else float(n)) * _UNITS[m.group(2)]
        at = m.end()
    if at != len(t) or total <= 0:
        raise SettingsError(f"'{text}' is not a length of time: write it as 90m, 1h, 1h30m, 7d, 2 weeks, a day")
    return total


def parse_speed(v):
    """A pace -> times real time (0: the waiting takes no time). See SPEED_HELP."""
    if isinstance(v, bool):
        raise SettingsError(f"{v} is not a speed: {SPEED_HELP}")
    if isinstance(v, (int, float)):
        x = float(v)
    else:
        t = str(v).strip().lower().strip('"').strip("'").strip()
        if t in _SPEED_WORDS:
            return _SPEED_WORDS[t]
        x = None
        for pat in (r"^(\d+(?:\.\d+)?)\s*x?$", r"^x\s*(\d+(?:\.\d+)?)$", r"^(\d+(?:\.\d+)?)\s*times(?: real time)?$"):
            m = re.match(pat, t)
            if m:
                x = float(m.group(1))
                break
        if x is None:
            m = re.match(r"^(.+?)\s*(?:\bin\b|\bper\b|/)\s*(.+)$", t)
            if not m:
                raise SettingsError(f"'{v}' is not a speed: {SPEED_HELP}")
            x = parse_duration(m.group(1)) / parse_duration(m.group(2))
    if x != x or x < 0 or x == float("inf"):
        raise SettingsError(f"'{v}' is not a speed: {SPEED_HELP}")
    return x


def parse_outage(text):
    """ "2026-12-14T06:00=2h13m=all" -> ["2026-12-14T06:00", 7980.0, "all"] (sim_run.py --outage)."""
    parts = [x.strip() for x in str(text).split("=")]
    if len(parts) != 3 or not all(parts):
        raise SettingsError(f"--outage {text}: write it as TIME=LENGTH=KIND, e.g. 2026-12-14T06:00=90=engine")
    try:
        secs = parse_duration(parts[1])
    except (TypeError, ValueError):
        raise SettingsError(f"--outage {text}: '{parts[1]}' is not a length of time (90, 2m, 2h13m)")
    return [parts[0], secs, parts[2].lower()]


def parse_value(text):
    t = text.strip()
    if t.lower() in ("true", "false"):
        return t.lower() == "true"
    try:
        return json.loads(t)
    except Exception:
        return t


def apply_sets(cfg, sets):
    """--set section.name=value (bot.set takes the bot's own names: --set bot.set.ev.min_prob=0.57)."""
    for item in sets or []:
        if "=" not in item:
            raise SettingsError(f"--set {item}: write it as section.name=value")
        key, val = item.split("=", 1)
        parts = key.strip().split(".")
        if len(parts) >= 3 and parts[0] == "bot" and parts[1] in ("set", "force", "consts"):
            cfg["bot"][parts[1]][".".join(parts[2:])] = parse_value(val)
            continue
        if len(parts) == 3 and parts[0] == "kits" and parts[1] in ("parts", "folder", "installer", "args"):
            v = parse_value(val)                       # --set kits.parts.sizing=core,size  or  =["core","size"]
            if parts[1] in ("parts", "args") and isinstance(v, str):
                v = [x.strip() for x in v.split(",") if x.strip()]
            cfg["kits"][parts[1]][parts[2]] = v
            continue
        if len(parts) != 2:
            raise SettingsError(f"--set {item}: write it as section.name=value")
        merge(cfg, {parts[0]: {parts[1]: parse_value(val)}}, where="--set")
    return cfg


def load(path=None, sets=None):
    """Settings as they come, then each settings file in the order given (one path or a list), then the --set items."""
    cfg = defaults()
    paths = [path] if isinstance(path, str) else list(path or [])
    for p in paths:
        if not p:
            continue
        if not os.path.exists(p):
            raise SettingsError(f"no settings file at {p}")
        if p.endswith(".json"):
            new = json.load(open(p, encoding="utf-8"))
        else:
            if tomllib is None:
                raise SettingsError("a .toml settings file needs Python 3.11 or newer (or use a .json one)")
            try:
                new = tomllib.load(open(p, "rb"))
            except tomllib.TOMLDecodeError as e:
                raise SettingsError(f"{p}: not readable as TOML ({e})")
        merge(cfg, new, where=p)
    return anchor_paths(apply_sets(cfg, sets))


def anchor_paths(cfg):
    """(2.4) A file or folder that the settings name relative to where the command is typed ([reaction] others,
    [kits] feeds_record) is made a whole path here: a run works inside its own folder, where such a name would point
    nowhere. A file of [reaction] others is looked for from where the command is typed, then from the kit's own folder
    (examples/others/size_aware.py)."""
    rc = cfg.get("reaction")
    if isinstance(rc, dict):
        name = str(rc.get("others", "builtin") or "builtin").strip()
        if name not in ("builtin", "none", ""):
            path, cls = name, ""
            i = name.rfind(":")
            if i > 1 and name[i + 1:].isidentifier() and name[:i].endswith(".py"):
                path, cls = name[:i], name[i:]
            path = os.path.expanduser(path)
            if not os.path.isabs(path):
                kit = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                for base in (os.getcwd(), kit):
                    if os.path.isfile(os.path.join(base, path)):
                        rc["others"] = os.path.abspath(os.path.join(base, path)) + cls
                        break
    kc = cfg.get("kits")
    if isinstance(kc, dict):
        rec = os.path.expanduser(str(kc.get("feeds_record") or "").strip())
        if rec and not os.path.isabs(rec) and os.path.isdir(rec):
            kc["feeds_record"] = os.path.abspath(rec)
    return cfg


def _toml(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, list):
        return "[" + ", ".join(_toml(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{json.dumps(k)} = {_toml(x)}" for k, x in v.items()) + "}"
    return json.dumps(v)


def toml_text(cfg=None):
    cfg = cfg or defaults()
    out = [f"# The simulator's settings (version {VERSION}). Every setting is here with what it does; a line you",
           "# delete goes back to the value it comes with. python sim_run.py --defaults writes this file again.", ""]
    for sec, body in DEFAULTS.items():
        out.append(f"[{sec}]")
        for k, (d, doc) in body.items():
            words, line = doc.split(), "#"
            for w in words:
                if len(line) + len(w) + 1 > 110:
                    out.append(line)
                    line = "#"
                line += " " + w
            out.append(line)
            out.append(f"{k} = {_toml(cfg[sec][k])}")
        out.append("")
    return "\n".join(out)


def flat(cfg):
    out = {}
    for sec, body in cfg.items():
        for k, v in body.items():
            out[f"{sec}.{k}"] = v
    return out


def changes(cfg):
    """What differs from the values the simulator comes with."""
    d = flat(defaults())
    return {k: v for k, v in flat(cfg).items() if d.get(k) != v}


def is_secret_name(name):
    n = str(name).lower()
    return any(w in n for w in SECRET_WORDS)


def is_ident_name(name):
    """A name whose NUMBER names someone: a chat id, a user id, an account number. Whole words only. (Up to version 1.2
    this looked for the letters anywhere in the name, found "uid" inside "liquidity", and so emptied the bot's
    ev.min_book_liquidity_usd: its thin-book rule ran switched off in every pack and every run.)"""
    n = str(name).lower()
    words = [w for w in re.split(r"[^a-z0-9]+", n) if w]
    return any(w in ("chat", "chatid", "uid", "userid", "account", "accountid") for w in words) or any(x in n for x in ("user_id", "chat_id", "account_id"))


def blank_secrets(obj, path=""):
    """A copy of a config with every key, password, token and address emptied. Names decide, wherever they sit. A number
    is left as it is unless its name says it names someone (is_ident_name): numbers are settings, not secrets."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if is_secret_name(k) and not isinstance(v, (dict, bool)) and k not in ("order_signer",):
                ident = is_ident_name(k)
                out[k] = "" if isinstance(v, str) or v is None else (0 if ident else v) if isinstance(v, (int, float)) else ""
            elif is_secret_name(k) and isinstance(v, dict) and k in ("auth",):
                out[k] = {kk: "" for kk in v}
            else:
                out[k] = blank_secrets(v, f"{path}.{k}")
        return out
    if isinstance(obj, list):
        return [blank_secrets(v, path) for v in obj]
    if isinstance(obj, str) and (obj.startswith("0x") and len(obj) >= 40 or "@" in obj and "." in obj):
        return ""
    return obj


def secret_values(conf, out=None):
    """The strings of a config that must not travel: every value under a key / password / token / address kind of name.
    Of an address on the web (an RPC URL) only its key-like parts count (a long piece of its path or query), so a public
    address that is also in the bot's code as its default is not taken for a secret."""
    out = [] if out is None else out
    if isinstance(conf, dict):
        for k, v in conf.items():
            if isinstance(v, (dict, list)):
                secret_values(v, out)
            elif isinstance(v, str) and len(v) >= 8 and is_secret_name(k) and v.lower() not in ("auto", "eoa", "proxy", "none"):
                if re.match(r"^(https?|wss?)://", v):
                    rest = v.split("://", 1)[1]
                    rest = rest.split("/", 1)[1] if "/" in rest else ""
                    out.extend(t for t in re.split(r"[^A-Za-z0-9_\-]+", rest) if len(t) >= 16)
                else:
                    out.append(v)
    elif isinstance(conf, list):
        for v in conf:
            secret_values(v, out)
    return out


def apply_parts(cfg):
    """A copy of the settings with every switched-off part ([parts]) written into the detailed setting it stands for.
    The simulator itself reads only the detailed settings, so this is the one place a part is turned off."""
    out = copy.deepcopy(cfg)
    p, lat, ex, feeds, think = out["parts"], out["latency"], out["exchange"], out["feeds"], out["think"]
    if not p["door"]:
        ex["door_checks"] = False
    if not p["trip"]:
        lat.update(net_out_ms=0.0, net_back_ms=0.0, front_ms=0.0, net_sd_ms=0.0)
    if not p["hold"]:
        lat["taker_hold_ms"] = 0.0
    if not p["wait"]:
        lat["wait_model"] = "none"
    if not p["moving_book"]:
        ex["match_book"] = "send"
    if not p["sizes"]:
        ex["sizes"] = False
    if not p["impact"]:
        ex["impact"] = False
    if not p["fees"]:
        ex["fee_schedule"] = []
    if not p["rest_fills"]:
        ex["rest_fills"] = False
    if not p["expiry"]:
        ex["expire_cancel"] = False
    if not p["failures"]:
        lat.update(fail_rate=0.0, timeout_rate=0.0)
    if not p["reads"]:
        lat.update(rest_ms=0.0, rest_sd_ms=0.0, cancel_ms=0.0, trade_list_lag_ms=0.0)
    if not p["results_wait"]:
        ex.update(resolve_s=[0.0, 0.0], redeem_s=[0.0, 0.0], auto_redeem_s=0.0)
    if not p["thinking"]:
        think.update(mode="zero", order_us=0.0)
    if not p["feed_delays"]:
        feeds.update(binance_ms=0.0, book_ms=0.0, oracle_ms=0.0, jitter_ms=0.0, rest_lag_ms=0.0)
    if not p["outages"]:
        out["outages"].update(plan=[], per_week={})
    if not p["rate_limits"]:
        out["rate_limits"].update(limits={}, signer_orders_per_s=0.0, signer_order_burst=0.0, signer_cancels_per_s=0.0,
                                  signer_cancel_burst=0.0)
    if not p["proxy"]:
        out["proxy"]["use"] = "none"
    if not p["chain"]:
        out["chain"].update(states="clob", mine_s=[0.0, 0.0], confirm_s=[0.0, 0.0], wallet_at="match", retry_rate=0.0,
                            fail_rate=0.0, redeem_fail_rate=0.0, gas_usd=0.0, approve_s=0.0, slow=[])
    if not p["pieces"]:
        out["pieces"].update(makers_per_level=1, bucket_makers=0, gap_ms=0.0, work_limit=0)
    if not p["reaction"]:
        out["reaction"].update(footprint=False, pull_share=0.0, undercut_share=0.0, others="none")
    if not p["candles"]:
        out["candles"].update(phase="run", phase_ms=0.0, close_on="push", close_ms=0.0, fields="bot", warm=False)
    if not p["hl_feed"]:
        out["hl"]["feed"] = False
    if not p["hl_venue"]:
        out["hl_venue"]["trade"] = False
    if not p["withdrawals"]:
        out["withdrawals"]["enabled"] = False
    if not p["connections"]:
        out["connections"].update(binance_streams=0, binance_msgs_per_s=0.0, binance_new_per_5min=0, binance_life_h=0.0, polymarket_idle_s=0.0,
                                  polymarket_beta_market=0, polymarket_beta_user=0, live_subs=0, live_frames_per_s=0.0, live_frame_kb=0.0,
                                  hl_open=0, hl_new_per_min=0, hl_subs=0, hl_msgs_per_min=0.0, others_open={})
    return out


def parts_off(cfg):
    return [k for k in DEFAULTS["parts"] if not cfg["parts"][k]]


def set_dotted(cfg, dotted, value):
    parts = dotted.split(".")
    d = cfg
    for p in parts[:-1]:
        if not isinstance(d.get(p), dict):
            d[p] = {}
        d = d[p]
    d[parts[-1]] = value
