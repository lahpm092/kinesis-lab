# What it actually did

Measured on 11 August 2026, on two pieces of real footage that are as different
as the test set gets: a daytime broadcast clip and a night panorama.

Client: Apple silicon Mac. Worker: RTX PRO 6000 Blackwell over Tailscale, 96 GB,
Windows, non-administrator.

Read this before trusting anything the app shows you.

---

## Throughput

| stage | rate | notes |
|---|---|---|
| relevance, VLM | **~2.8 s per 8 s window** | Qwen3-VL-8B at 4-bit, contact sheet of 4 frames. ~50 min for a two-hour match before the prefilter takes its share. |
| VLM load | 17 s | 4-bit NF4, holds about 6 GB of the 96 |
| segment, `detect` tier | 0.35× realtime | RetinaNet at 12.5 fps, 960 px, on the Mac |
| pose, remote | 3105 skeletons in 168 s | RTMPose-x on the box |
| pose, local CPU | 4317 skeletons in 625 s | same stage, no GPU: 3.7× slower |
| identify | 3.2 s per track | one montage of six crops per track |
| metrics, profiles, valuation, training | < 1 s | pure arithmetic over the artifacts |

## Relevance filter

**SNGS-021**, 30 s, 1920×1080, daytime, continuous play. Four windows, all
labelled `live_play` at 0.98 confidence, all correct. Kept 100%.

**master_2nd**, 3.3 min, 3200×1588, a night match under floodlights on a worn
pitch. 25 windows, all `live_play` at 0.95, all correct. Kept 100%. The model's
own reason on one window: *"Wide shot of players running on pitch under lights."*

This second file is why the prefilter no longer tests for green in absolute
terms. Its mean RGB is 37, 40, 36 — real grass, but so dark that a
"green exceeds red by 12" test scored **zero across the entire match** and the
first version of this stage discarded all of it. It now uses green chromaticity,
`g / (r + g + b)`, with thresholds set relative to each match's own distribution.

## Identification

SNGS-021, 83 player tracks:

```
teams          white 39 tracks -> A,  blue 31 -> B     (correct)
goalkeeper     1 track flagged, blue #1                (correct)
squad number   read on 22 of 83 tracks (26%)
names          0 accepted
merged         83 tracks -> 75 people, 14 of them numbered
```

The 26% number read rate is worth putting next to the predecessor project, which
reported 12%, 6% and 0% on three clips with a purpose-built jersey OCR. Reading
the number off a montage of six crops with a video-language model is materially
better than reading it off single frames.

Zero names accepted is the correct answer, not a failure: these are SoccerNet
sequences of players the model has no reason to recognise, and a proposed name
that neither a team sheet nor a public source confirms is not an identification.

Number-based merging works: `B-13` was assembled from two separate tracks into
28 s of continuous observation.

## Tracking

83 player tracks for what should be 22 players. Fragmentation is the main
weakness of the `detect` tier, and the tracker is deliberately timid — an
association that is not obvious starts a new track, because a broken track costs
observed time while a wrong merge fabricates a sprint between two people.

One bug found here was worth about half of it: the tracker predicted every track
forward by the frame clock rather than by how long that particular track had
been missing, so anything that dropped a frame was placed one frame ahead of
itself and lost its association. Fixing it took the count from **155 to 83** with
no other change. The SAM 3.1 tier should improve on this again — masklet ids are
what it is for — but its weights are gated and were not available for this run.

## Calibration, and the numbers it broke

No pitch landmarks were marked, so both matches used the stature-derived scale:
**23.6% relative error** on SNGS-021, tagged `modelled`, as designed.

That error is not cosmetic. The first full run published

```
a_peak    31.09 m/s^2
d_peak   -25.54 m/s^2
knee_flex_swing  180.0 deg
```

None of which a human body can produce. A camera cannot see a 31 m/s²
acceleration; what it saw was a broken scale, and printing the number would have
laundered a calibration error into a measurement.

Every metric in the catalogue now carries plausibility limits — the edge of what
a body can do, set wide enough that a genuine world record passes — and a value
outside them is published as **null with the reason**, with the raw number kept
under `rejected` for diagnosis. On re-run, the surviving values are all
physically sensible.

**The fix for an operator is to mark four pitch landmarks per camera.** It takes
a minute per venue, it converts the whole chain from `modelled` to `measured`,
and the leave-one-out reprojection error is published in metres so you can see
whether it worked.

## What a 30-second clip cannot support

Of 40 catalogue metrics, the best profile from SNGS-021 publishes 11 and
withholds 29. That is the observation-time gates working:

```
v_max              needs 120 s observed;  had 30
per-90 rates       need  300 s;           had 30
braking slope      needs 5 braking efforts
cod deficit        needs 8 turns and 90 s
```

Nothing was priced, because the physical index has no measurable inputs on 30
seconds of footage. `finance` returned a book of €0 over 0 priced players and
said why for each — which is the behaviour we want and not a bug to route
around.

**The tool needs full matches.** Its gates are set for them, and on 30-second
clips it will correctly tell you it does not know.

## Self-test

```
python tests/selftest.py     ->  60 passed, 0 failed
```

Synthetic movement with known answers: a sprint generated from a known time
constant comes back out with that time constant (fitted τ 1.250 against 1.250,
r² 0.999), a 90° turn is detected as a turn, 8 cm of position noise does not
invent an acceleration above 12 m/s², a homography round-trips to 1.6e-13 m, two
crossing players stay two tracks through dropped frames, and a segment boundary
retires them.
