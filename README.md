# AI Creative Operator

A small pipeline that turns an ad brief into a finished vertical video ad:

**Brief → Strategy → Storyboard → Video generation → QA → Final asset**

It is a command-line tool. Each job is one JSON file on disk that records every decision, attempt,
error and score, so a job can be inspected, resumed after a failure, and never pays for the same
take twice.

**Time spent:** about 2.5 hours of active work: roughly 25 minutes of planning, 70 of building
and review, and under an hour on the real runs, the fixes they led to and these docs. Rendering
and queue time is not counted.

## Result

**[`output/nomadguard_ad.mp4`](output/nomadguard_ad.mp4)**: 12 seconds, 1080x1920 (9:16), H.264,
30 fps, stereo audio.

It came out of one unattended `aco run` on the NomadGuard brief. The whole record of that run is
in [`output/nomadguard_ad.job.json`](output/nomadguard_ad.job.json), and `aco run --dry-run`
replays it without keys or spend.

| Step | What happened |
|---|---|
| Strategy | 3 angles scored on 4 dimensions: "The Exhale" 34/40, "Walk Into the Storm" 29, "The Half-Packed Bag" 28. The top scorer was selected |
| Storyboard | 4 scenes (3 + 2 + 3 + 4 s), one look for the whole ad, 3 captions, an end card |
| Take 1 | Creative QA 7 / 8 / 5 / 7 / 5 (realism, consistency, brief, hook, ad quality). Failed: the moment of relief read as pain, right where the brand is named |
| Take 2 | Generated again with the reviewer's corrections added to the prompt. 7 / 8 / 7 / 7 / 7. Passed |

Why "The Exhale", in the system's own words (the full text is under `strategy.selection` in the
job record):

- **Why selected:** "It shows the brief's core problem and promise in one simple moment: a flight
  is cancelled, and the traveler goes from tense to calm."
- **Audience insight:** "The hard part is the uncertainty right after the bad news, when they are
  alone and unsure what happens next."
- **Why it may perform:** "The opening pairs a tense face with a question frequent travelers will
  recognise, which gives them a reason to keep watching."

What the reviewer still faults in the final take: in a still frame the exhale
at about 6 seconds can read as strain, a sign in the background of the opening carries garbled
glyphs, and nothing shows what the service does beyond the captions (the brief gives no features
to show, and the pipeline is told not to invent any).

### What the real runs showed

- **The reviewer is not a rubber stamp.** A test-pattern clip scored 1 to 2 on every dimension.
  Of the four real takes it reviewed, two failed and two passed.
- **Resume holds with real money.** A paid run interrupted mid-render resumed on the same
  provider job, and the account showed one charge.
- **The reviews changed the rules, not the pass marks.** The first two reviewed takes lost points
  for a caption on the face and an end card over the closing expression. The layout and the
  storyboard rules were changed; the final ad is the first run after that.
- **Spend:** 130 Higgsfield credits in total: a 3-second probe (7.5) and four full takes
  (30 to 32.5 each).

## How it works

```
briefs/nomadguard.json
   │
   │ PLANNING     strategy: 3 angles, each scored on a rubric, the top one selected
   │              storyboard: shared look, 3-4 scenes, captions, end card
   │              (Claude, structured output; every rule re-checked in code, one repair round)
   │
   │ GENERATING   the storyboard becomes ONE multi-shot prompt for the whole ad
   │              cost estimate → credit ceiling → submit → job id saved → poll → download
   │              (Higgsfield, or the mock provider)
   │
   │ EVALUATING   technical QA on the raw take (ffprobe + full decode)
   │              finishing: 1080x1920, 30 fps, captions + end card, loudness (ffmpeg + Pillow)
   │              technical QA on the delivery file
   │              creative QA: 10 frames to a vision model, 5 scores with evidence
   ▼
FINALIZED   passed both QAs
REJECTED    failed QA after the allowed attempts (the asset is kept for a person to look at)
FAILED      stopped on an error; `aco resume <job>` continues from the stage that failed
```

| Path | What it holds |
|---|---|
| `src/creative_operator/pipeline.py` | The state machine: stages, retries, resume, budget |
| `stages/strategy.py`, `stages/storyboard.py` | Prompts plus the rules the answers must pass |
| `stages/prompt_builder.py` | Storyboard → one multi-shot prompt in Kling's shot format |
| `providers/base.py` | `VideoProvider`: `estimate_cost`, `generate`, `get_status`, `get_result` |
| `providers/higgsfield.py`, `providers/mock.py` | The real provider and a test double that renders a clip |
| `post/assemble.py` | Finishing: delivery format, captions, end card, audio |
| `qa/technical.py`, `qa/creative.py` | The two QA steps |
| `llm/` | The Claude client, plus record and replay of its answers |
| `store.py`, `models.py` | One JSON file per job, written atomically; all data shapes |

## Setup

Needs Python 3.11+, [uv](https://docs.astral.sh/uv/) and ffmpeg.

```bash
uv sync
```

For real runs, two sign-ins (neither is needed for the dry run or the tests):

```bash
ant auth login          # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
higgsfield auth login   # Higgsfield CLI: https://github.com/higgsfield-ai/cli
```

## Run

```bash
uv run aco run --dry-run        # no keys, no spend: recorded Claude answers + a generated test clip
uv run aco run                  # the real thing: Claude plans, Higgsfield generates
uv run aco run --provider mock  # Claude plans and reviews, the video is a test clip
uv run aco status <job>         # state, attempts, scores, errors
uv run aco resume <job>         # continue a failed, timed-out or interrupted job
uv run aco list
uv run pytest
```

Useful options: `--brief <file>`, `--storyboard <file>` (skip planning), `--model <video model>`,
`--param name=value` (a model setting, repeatable).

Everything for a job lands in `runs/<job>/`: `job.json`, the prompts and answers of each Claude
call (`llm/`), the raw take, the caption and end-card images, the delivery file and the frames
that were reviewed.

Settings are environment variables: `ACO_MAX_CREDITS` (credit ceiling per job, default 60),
`ACO_MAX_ATTEMPTS` (default 2), `ACO_VIDEO_MODEL`, `ACO_LLM_MODEL`, `ACO_POLL_TIMEOUT`,
`ACO_MIN_SCORE`, `ACO_MIN_MEAN_SCORE`.

## AI and video providers

| Job | Provider | How it is used |
|---|---|---|
| Strategy, storyboard | Claude Opus 5.6 (`claude-opus-5-6`), Anthropic Python SDK | Structured output straight into Pydantic models, effort `high` |
| Creative QA | Claude Opus 5.6, vision | 10 frames per take, 5 of them from the first 3 seconds, scored on 5 dimensions with evidence |
| Video | Kling 3.0 (`kling3_0`, pro mode, native audio) through the Higgsfield CLI | One 9:16 text-to-video generation for the whole ad |
| Finishing | ffmpeg + Pillow, local | Delivery format, captions, end card, loudness |

`VideoProvider` is the seam for another video service: four methods, and the pipeline knows
nothing else about Higgsfield. The mock provider implements the same four and renders a real,
playable test clip, so the whole pipeline, finishing and QA included, runs in the tests.

## Technical decisions

1. **One generation for the whole ad.** The storyboard is sent as a single multi-shot prompt
   instead of one clip per scene. Separate clips drift in face, wardrobe and grade, and the result
   reads as stitched footage. One generation keeps one person and one look; the cost is less
   control over each shot.
2. **The video model never draws text.** Generated lettering is unreliable, so the prompt asks for
   clean, unbranded frames, and the hook caption, captions and end card are drawn with Pillow and
   laid over the video with ffmpeg. The brand name and call to action are always spelled right.
   The storyboard is told where they sit (captions two thirds down, the end card over the lower
   half), so each shot is composed around them.
3. **The model proposes, code decides.** Claude returns typed data (structured output into
   Pydantic models). The rules are then checked in code: total length, a hook of at most 3 seconds,
   caption length, no invented numbers or claims, and that the selected angle really is the top
   scorer. A broken rule gets one repair round with the broken rules listed, then the job stops.
   Creative QA works the same way: the model gives scores with evidence, and the pass rule (every
   score at least 6, mean at least 7) lives in code. The reviewer is never told the pass marks,
   so it cannot turn a fail into a pass by adjusting its scores.
4. **State on disk, written before it is needed.** The provider's job id is saved before the first
   poll, so an interrupted job resumes by polling, not by submitting again.
5. **Errors are sorted, not just caught.** Transient ones (rate limits, failed reads, dropped
   downloads) retry with backoff. Permanent ones (content refusal, sign-in, budget) stop with a
   message that says what to do. A submit is the one call that costs money, so its default is
   reversed: unless the provider names a rejection, a failed submit counts as "outcome unknown"
   and is never sent again automatically, because the first one may already be paid for. This
   also holds when the process is killed mid-call. A person settles it on resume, with the
   provider's job id (`--provider-job <id>`, checked with the provider first) or `--resubmit`.
6. **A credit ceiling.** Each take is priced before it is submitted and refused if the job would
   pass `ACO_MAX_CREDITS`. If the price cannot be read, the job stops rather than skip the check.
7. **A CLI, not a UI.** The job file is the interface; `aco status` prints it for people.
8. **Higgsfield through its own CLI.** It already owns sign-in and billing, so no keys pass
   through this code. The price is parsing a CLI's output, which is kept in one small adapter.

## Trade-offs and limits

- Creative QA looks at still frames. It cannot judge motion or audio.
- The pass marks (every score at least 6, mean at least 7) are not checked against people's
  scores. The reviewer's scores sit in a narrow band of 5 to 8, so one point decides a take.
- The default credit ceiling of 60 pays for two takes of up to 12 seconds. A longer storyboard
  needs `ACO_MAX_CREDITS` raised before its second take; the job stops and says so.
- Caption times follow the storyboard's planned scene lengths. The model's real cuts can land a
  little earlier or later.
- A failed creative review regenerates the whole ad; there is no per-scene retry.
- The JSON store assumes one process per job. There is no locking.
- A real rejection worded in a way the adapter does not know stops the job as "outcome unknown"
  and costs one `--resubmit`, which is the cheap side to be wrong on.
- Only 9:16 briefs are accepted; the size checks and the finishing step assume vertical video.

## Tests

`uv run pytest` needs no keys: the mock provider renders a real clip and Claude's answers are
scripted. The 29 tests (47 cases) sit where a mistake costs money or ships a bad ad: never
paying twice (resume, unconfirmed submits, downloads that stop early, the credit ceiling), the
rules the model's answers must pass, and QA being able to fail a take.

## Intentionally not implemented

- A web UI, a database or a queue
- A second real video provider (the interface is there; one adapter is implemented)
- Per-scene generation with stitching, voice-over, licensed music
- Automatic prompt experiments across several takes

## With another day

1. **Find a lost take automatically.** After an unknown-outcome submit, search the provider's
   job list for the same prompt and time, and adopt the match, so a person is asked only when
   that search is ambiguous.
2. **Let creative QA see motion and hear audio.** It judges still frames today. Denser frames
   around each cut and a pass over the audio track would catch what stills hide.
3. **Check the judge against people.** Score a small set of takes by hand and compare, before
   trusting the pass marks of 6 and 7.
4. **More control per shot.** Generate a key frame for the lead character first and pass it as
   the start image, so identity is fixed before any video credit is spent.
5. **A/B the hook.** Generate two openings for the same storyboard and keep the one that scores
   higher on the first three seconds.
