# Fantasy Mania notes for Claude

- Always `git pull` (or fetch and rebase) right before editing and before pushing. Never push a copy of
  build.py that was made before the latest commit on main: that has wiped out other changes before.
- STANDING OVERRIDE, check every week until lifted: Carnell Tate (TEN WR) manually held at 0 projected
  points in `adjustments.json` as of the Week 16 build (Dec 24, 2026) -- low-grade ankle sprain from a
  hip-drop tackle in the Week 15 MNF loss at the Colts (Dec 20), reported week-to-week by Adam Schefter.
  User's own words: "lower tate to 0 until i say otherwise or until hes officially back at particke [sic,
  practice]." This is NOT a one-week fix -- `adjustments.json`'s "week" field only applies for the one week
  it names (build.py ignores it otherwise), so each new week's build needs Tate re-added to that week's
  `adjustments.json` with `"abs": 0`, same as this one, until EITHER the user explicitly says to stop,
  OR an official NFL injury report shows Carnell Tate as a full or limited practice participant (check
  before assuming -- don't lift this just because the model's own number looks reasonable again; the user
  wants his own practice-status word or the user's own say-so, not inferred health). Remove this bullet
  once the user lifts it or he's confirmed back at practice.
- `site_extras.py` runs after build.py in `.github/workflows/update.yml`. It adds the move from
  fantasymania.pages.dev to fantasymania.org (carries saved data, skips home-screen apps), the canonical
  and site-name tags, robots.txt and sitemap.xml. Keep that workflow step and don't add these to build.py.
- `seo_pages.py` runs after that (about once an hour) and makes /players/<name>/ and /rankings/ pages for
  Google by opening the built app in a hidden browser and saving each real profile and rankings view. It
  makes no API calls. Keep that workflow step too. Profile or rankings design changes in build.py flow into
  these pages automatically.
- seo_pages.py also makes /players/<name>/game-log/ (the profile cut down to its game log), /teams/ and
  /teams/<team>/ (depth chart incl. kicker, snap share, target share, game logs against), and
  /insights/schedule-strength/ and /insights/defense-vs-position/. Rankings pages use the Projections view
  with "Week N" titles. Reloading any of these pages opens the normal app (HANDOFF script).
- Start/sit pages (/start/ and /start/<a>-vs-<b>/): seo_pages.py calls start_sit.py, which writes
  start-data.json, sitemap-start.xml, _routes.json and copies start_worker.js to public/_worker.js. The
  worker makes each matchup page on request and only runs for /start addresses. Pair rules and nicknames
  are at the top of start_sit.py.
- Shared trade links (/trade/<a>-and-<b>-for-<c>/, optional ?n=&sf=1&hz=&st=): the same worker (start_worker.js,
  routes in start_sit.py) opens the app's Quick Trade with those players; the app's "Copy trade link" button
  (fmTradeLink in build.py) makes them. Not in any sitemap.
- site_extras.py also adds the homepage "Who should I start?" button and "Explore Fantasy Mania" links, the
  share preview (og.png + og/twitter tags), llms.txt and the Bing IndexNow key file (key in site_extras_key.py).
  indexnow.py runs after deploy once a day and sends the sitemap pages to Bing.
- Page size: build.py packs the player data before writing the page (`_pack` near `payload =`): each team's
  position group ("room") is stored once, and game logs / similar players / weekly room rows store field
  names once. A small function in the payload rebuilds the exact same DB before the app runs. Keep that
  step when editing the payload; new per-player fields work as usual.
- The app script is inline in index.html again. The /js/fm-<hash>.js split (_fm_external in build.py) was turned off on
  Dec 1 because Google stopped refreshing pages right after it went live (Nov 12). Don't turn it back on without checking.
- Start/sit pages shown to Google: RB/WR only when both players project 7+ (MIN_PROJ in start_sit.py); everything not in
  this week's sitemap list gets noindex (listed() in start_worker.js).
- Weekly Google refresh is automatic: start/sit sitemaps carry the week's start date (Tuesday) as lastmod, not "today";
  sitemap-top.xml (start_sit.py, TOP_QUOTA per position) lists this week's most-searched matchups and is in robots.txt;
  rankings pages link those top matchups ("Top Week N start/sit questions").
- The live site is https://fantasymania.org.
- The "Scoreboard" look (look/look.css + look/look.js) is the real site's look now. `apply_look.py` runs in the
  workflow right after site_extras.py and before the Google pages step, so seo_pages.py's saved pages (players,
  rankings, teams, insights) pick it up too. It writes the boosted CSS/JS to public/look/ and links them from
  public/index.html and public/fantasy.html. continue-on-error, so a problem there never blocks the real site.
  There is no /preview/ side page anymore (removed, along with look_preview.py) -- style changes go straight
  to the real site via look/look.css and look/look.js.
- build.py already links the Barlow Condensed Google Font (near the top of the big script, next to the
  Outfit link) -- it must keep the `ital,wght@...` axis with the `1,` (italic) weights in it, or every
  `font-style:italic` rule in look.css silently falls back to a synthesized/oblique slant instead of the
  real italic cut.
- `graphics_tool.html` (repo root, committed) is a standalone, unlisted, client-side-only page copied
  verbatim to `public/graphics/index.html` by build.py, which also writes `public/graphics/data.json`
  (top-40-per-position real projections: name/team/opponent/points/headshot/logo). It's a 1080x1350
  "board" (POSITION + SLIDE tabs, "Clean view" to hide chrome) the user screenshots for social posts.
  No manual-entry UI exists in it yet.
- Weekly Rankings, 20 per page, Player PNG: On now renders as a 2-column x 10-row grid (ranks 1-10 left,
  11-20 right) with an open right-side backdrop for the user's own player-cutout PNG, instead of the old
  single-column 20-row list -- Dec 2026 ask, scoped to exactly that one combination. 12/16-per-page On
  mode, every Player PNG: Off density (incl. 20), and Waiver Wire (On and Off) are untouched -- confirmed
  via Playwright screenshots of all of them after the change, pixel-same as before. New CSS/markup is all
  under a `.p20g` class (draw() toggles it on #board only when MODE==='rankings'&&OV&&PER===20, specifically
  checking MODE and not just OV&&PER===20 because PER stays whatever it was last set to in Rankings mode
  even after switching to Waiver Wire, where the Per Page control is simply hidden, not reset). Card height
  is fixed (91.75px, derived from the fixed 1080x1350 canvas: 958px available / 10 row slots per column,
  minus 9 gaps), not flex:1-stretched, so the real second slide (21-32, only 12 players when 32 are
  available) splits 6+6 across the two columns and leaves blank space below rather than rendering giant
  rows -- this was the point of making it fixed rather than proportional. Long last names (verified against
  "Christian McCaffrey" and "Rhamondre Stevenson") auto-shrink via the existing shrinkFit() helper, called
  from fitOnDensity() same as the old p16/p20 .nm shrink did -- first version of this new call passed
  shrinkFit the full parentNode.clientWidth with no padding subtracted, which clipped both those names since
  the parent's own 8px-each-side CSS padding isn't subtracted out automatically; fixed to match the existing
  `.rows.p20 .nm` call's own pattern (subtract left+right padding from the box before handing shrinkFit the
  budget). DST rows (no human first/last name) skip the first-name line and put the team/logo on the bigger
  line instead, same idea as the old layout's isD branch. Header and footer markup were untouched (both
  already matched the spec exactly: footer already read "Full top 32 {POS} rankings at", capped via
  `rows=(D.pos[POS]||[]).slice(0,32)`).
- Save Image (graphics_tool.html, `#bsi` button / `saveImage()`): the v2 overlay's preview `<img>` was set
  to a `blob:` object URL (`htmlToImage.toBlob()` + `URL.createObjectURL()`). User reported long-press on
  iOS wasn't bringing up the native "Save to Photos" item (screenshotted what it should look like, from a
  normal photo elsewhere) -- only "Copy" was showing, sometimes nothing. Root cause: iOS Safari's long-press
  image context menu doesn't reliably treat a `blob:`-sourced `<img>` as a saveable photo. v3 fix: switched
  to `htmlToImage.toPng()`, which returns a `data:image/png;base64,...` URI directly -- data URIs trigger
  the full native menu (Save to Photos included) consistently. "Download instead" button now points at the
  same data URI instead of the old blob. Verified the overlay/wiring end-to-end via Playwright with a
  stubbed `htmlToImage.toPng` (the real cdn.jsdelivr.net-hosted library can't load from this sandbox, no
  network access to it here) -- confirmed `#siImg.src` comes back as a `data:image/png` URI and the
  close/reopen cycle doesn't error. Could not verify the actual iOS long-press menu itself (no iOS device
  in this sandbox) -- that still needs a real on-device check once this deploys.
- Planned next build: a manual "Waiver Wire" mode in graphics_tool.html (top-12, one slide, same row/
  board template, reusing the existing header/row/footer styles) since there's no automatic way to know
  what's available in the user's league. Needs: (1) build.py also emits an *uncapped* flat all-positions
  player array in data.json (top-40-per-position isn't enough pool for waiver names), (2) a type-to-
  filter player search per rank slot (reuse the app's existing `.srch` live-filter pattern) that
  auto-fills photo/team/opponent from that array and seeds an editable points field, (3) header says
  "WAIVER WIRE" / "Top 12 Waiver Wire Pickups", footer says something generic like "View rankings for
  every player at fantasymania.org" instead of "Full top N ___ rankings" (no "next 32" to point to).
  Purely client-side/in-memory, no persistence needed -- filled in fresh each week before screenshotting.
- Future idea -- decided plan, not yet built. Make the Waiver Wire graphic automatic instead of manual,
  top 5 per position (QB/RB/WR/TE only, no K/DST), each position in its own tab the same way the
  existing weekly-rankings board has a POSITION tab row -- e.g. a "Waiver Wire" mode with its own
  QB/RB/WR/TE sub-tabs, each rendering that position's top-5 board. User explicitly wants TWO PHASES,
  in this order, and said not to touch phase 2 until phase 1 is approved:
    1. DESIGN FIRST, no data/backend work yet: build 2-3 mockup variants of the top-5 board. Same visual
       system as the existing rankings board (FANTASY MANIA wordmark, colors/fonts, footer banner style)
       but: headline says "WAIVER WIRE RATINGS" (or similar -- exact wording TBD) instead of "<POS>
       RANKINGS"; only 5 rows, not 12; those 5 rows get their own redesign pass to be bigger/more
       zoomed-in (more like the single-big-hero-photo + large rows the user referenced from an NFL
       Fantasy/ESPN Fantasy Twitter example) rather than just the existing 12-row template cut down to 5.
       This is the very first thing to do next session -- present options, wait for a pick, THEN move on.
    2. Once a design is picked: wire up real data and the ranking algorithm (see below), and -- new
       requirement -- every one of the 5 auto-picked players must be individually swappable: the user
       can click/tap a slot and manually replace that pick with a different player if the algorithm's
       choice doesn't make sense to them, same as the manual tool lets them pick freely. So the end
       state is "auto-filled by default, manually overridable per slot," not purely automatic.
  Data source -- REVISED after checking Sleeper's docs in full: the user wants standard PPR 10-12 man
  REDRAFT leagues specifically, not dynasty/keeper/best-ball. Confirmed (by reading every endpoint in
  Sleeper's docs) that Sleeper's trending API has NO way to scope by league size, format or scoring --
  `trending/add`/`trending/drop` is one flat global number blended across all of Sleeper's leagues,
  which skew heavily dynasty/best-ball/keeper, and there's no "list leagues by type" endpoint either, so
  there's no way to build a standard-only sample from Sleeper. That ruled Sleeper out as primary, despite
  the earlier "same users, simpler" reasoning -- it doesn't do the one thing that matters most here.
  So: ESPN is primary after all, Sleeper's `/v1/players/nfl/trending/add` is the fallback if the ESPN
  route doesn't pan out live (accepting its dynasty-contaminated blend). The real, community-documented
  ESPN mechanism for "% owned" (found via web search, not the `leaguedefaults/{id}` guess, which turned
  out to be undocumented beyond "id 3 is used in two examples with no explanation of what it means):
  `GET .../seasons/{year}/segments/0/players?scoringPeriodId=0&view=players_wl` with a header
  `X-Fantasy-Filter: {"filterActive":{"value":true}}` -- player objects carry an `ownership.percentOwned`
  field. Caveat carried over from the Sleeper writeup above: this ESPN number is also league-agnostic,
  blended across every ESPN league regardless of size/scoring, not scoped to standard 10-12 team PPR
  redraft -- so it has the same shape problem Sleeper has, just a different (and probably less
  dynasty-skewed) blend. A probe for both was added to build.py right after the ESPN injury-report
  fetch (same try/except-and-log pattern, changes nothing else): it prints what each one actually
  returns to the GitHub Actions build log, to replace guessing with a real look at the data before
  wiring either into the feature for real.
  Availability threshold: settled at >=40% available (rostered in <=60% of leagues) -- user's call,
  closing out the 40-vs-50 discussion above.
  Round-1 probe results (from the live GitHub Actions build log, production, not this sandbox which
  has no network access to either host): ESPN's players_wl + X-Fantasy-Filter came back a flat 404.
  Sleeper's trending/add worked but only returns raw add-counts ({'count':1101667,'player_id':'13322'}),
  not a percentage -- confirming the scoping caveat above, not fixing it.
  Round-2 probe results, confirmed live in production: ESPN's leaguedefaults/3 (global PPR defaults, no
  league ID) with X-Fantasy-Filter set to {"players":{"limit":2000,"sortPercOwned":{"sortAsc":false,
  "sortPriority":1}}} WORKS -- returned 1000 players, all with a real ownership.percentOwned. This is
  the same leaguedefaults/{id} shape abandoned earlier in this file as undocumented; it needed the
  X-Fantasy-Filter header, which the first attempt (round 1) didn't send to this particular endpoint.
  players_wl with no header also worked but caps at 50 players (not worth using over leaguedefaults/3).
  Sleeper's full /v1/players/nfl dump also works (real injury_status/status + espn_id) but isn't wired
  in yet -- not needed since our own existing ESPN-injury-report pipeline already excludes OUT/IR/PUP
  players from the graphics data before Waiver Wire ever sees them. Fleaflicker 404'd -- dropped.
  NOW WIRED FOR REAL (not just a probe): build.py fetches leaguedefaults/3 every build and attaches a
  real "a" (available%, i.e. 100-percentOwned) field to each graphics-data player, matched by name+
  position via a module-level `_name_key()` helper. (Found and fixed a real bug here during review:
  the first version reused the existing `_ek()` normalizer from the ESPN-injury-report block, but that
  function is only defined AFTER that block's own network call succeeds -- so if ESPN's injury feed
  ever fails, `_ek` never gets bound, and the NameError would have silently broken the ENTIRE graphics
  data file, not just Waiver Wire. `_name_key()` is a standalone module-level function with no such
  dependency.) graphics_tool.html's Waiver Wire view now filters to real avail>=40%, sorted by
  projection among eligible players first then backfilled by next-most-available if fewer than 4 clear
  the bar, and shows a real "XX% AVAIL" badge on each row. If a build ever ships with no "a" data at all
  (ESPN unreachable that run), it falls back to the old deeper-slice placeholder with no avail% shown --
  never fabricated. Not yet done: the hot-streak/recency boost (ranking step 5) and the per-slot manual
  override UI -- still pending, lower priority than getting real availability data wired, which was the
  main blocker.
  Ranking logic the user wants, in this exact order (decided, not just brainstormed):
    1. Start from Fantasy Mania's own upcoming-week projection/rating for every player at the position
       (already computed each build; ready "by Tuesday morning" per the existing stale-banner logic).
    2. Filter to players available/unrostered in >=40% of leagues (rostered in <=60%) to count as a real
       "waiver" player, not just a good player who happens to be gettable in only the deepest leagues.
    3. Drop anyone on bye this week outright (zero value regardless of rating -- don't recommend a
       pickup who can't even play).
    4. Hard-exclude anyone currently injured (explicit ask: "we have a lot of good players that's
       available that's injured" and they should never show up here).
    5. Give a recency/hot-streak boost to someone who just had a strong week, so a breakout surfaces
       even if their rest-of-season rating is still modest.
    6. Take the top 5 remaining per position for the board.
  Manual override UI: each of the 5 slots is tappable; tapping one reveals a hidden "Edit" affordance
  (invisible until clicked) to swap in a different player by hand, for whenever the algorithm's pick
  doesn't make sense to the user.
- Trade analyzer, "Quick trade check" (no teams entered, trQuickRaw() in build.py): investigated a user
  report that it can look "broken" on an uneven trade (e.g. several good-not-great players for one elite
  player). Root-caused with real numbers pulled live via Playwright from trCtx(): every player's trade
  value (`.tv = raw^1.3`) is already points-above-replacement-level, so a true scrub/backup already
  contributes almost nothing to a side's total regardless of body count (verified: Jordan Mason + George
  Pickens for Christian McCaffrey isn't close, 76 vs 162). But two genuinely good complementary players
  CAN legitimately add up to close to one elite player's value (verified: James Cook + Pickens vs McCaffrey
  alone, 171 vs 162, ~5% apart) -- that's not a bug, that's realistic trade value, and the existing tiered
  verdict wording (ag<.05 "Basically even", <.12 "Close, slight edge", <.25 "Leans", else "Big edge") was
  already in place and already said things like "Close, slight edge to them" rather than flatly declaring
  a loser -- so the actual gap wasn't the per-player math or the verdict tiering, it was that the app gave
  no guidance for HOW to judge a close call without knowing either roster. Added (not a rewrite of the
  value math, just a new paragraph appended to the existing verdict card): when the two sides have a
  different player count AND the trade is inside the "not a blowout" zone (ag<.25), a generated line names
  which side is getting the "pile" (with its position breakdown, e.g. "4 WR, 1 RB") and which side is
  getting the concentrated star(s), and tells each side what to check on their own bench to decide if it's
  good for them -- e.g. "It favors them if they actually need depth at 1 RB, 1 WR -- not if their bench
  there already looks like this. It favors you if Christian McCaffrey clearly beats what you already have
  at RB." Shown only in that close/uneven zone -- a true blowout (Mason+Pickens case) or an even 1-for-1
  trade shows no such line, since the value gap alone already answers it there. Verified all cases (a
  blowout, a close 2-for-1, the original 5-for-1, an even 1-for-1, and the reverse direction of the close
  trade) live via Playwright against a rebuilt local copy, including a full-page screenshot of the close
  case to confirm it renders cleanly inside the existing verdict card. No change made to trSide(), TRW,
  trTax(), or the tv=raw^1.3 stretch -- those were all confirmed correct, only the verdict copy changed.
