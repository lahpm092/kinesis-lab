# The pipeline

Ten stages. Each reads artifacts and writes exactly one, so every stage is
restartable and the whole thing is inspectable with `cat`.

```
store/matches/<id>/ingest.json      relevance.json  segment.json
                   calibrate.json   pose.json       identify.json   metrics.json
store/players/<id>.json
store/valuation.json                store/training.json
```

---

## 00 ingest

`ffprobe`, a poster frame, and a content-addressed id — size plus a hash of the
first and last megabyte, so a two-hour file is registered in well under a second
and re-adding it does not duplicate it.

Publishes warnings the operator should know before spending hours of compute:
under 24 fps means contact time and peak joint velocities are under-resolved;
under 700 px of height means distant players will fall below the 48 px floor and
their skeletons will be dropped.

## 01 relevance

Windows of 8 s, four frames each, arranged as a contact sheet and labelled by the
video model as one of `live_play`, `stoppage`, `replay`, `studio`, `crowd`,
`graphic`, `warmup`. Only `live_play` is kept.

A local prefilter answers the easy half first — a window with essentially no
pitch in it is not live play — so a studio segment costs no model call. It only
ever routes; the model decides everything else.

Kept runs are padded 1 s each side, runs closer than 3 s are bridged, runs
shorter than 4 s are dropped, and the survivors are stream-copied into
`work/<id>/play.mp4`. Copy cuts land on keyframes, which is why the padding is
there.

The artifact publishes `segments`, the map from a time in `play.mp4` back to a
time in the source. **Downstream stages must not differentiate position across a
splice.** `kinematics.runs_from_track` enforces this by splitting on a segment
change, and `detect.Tracker` retires every track at one.

Without a reachable model this stage still runs on the prefilter alone. That is
much blunter — replays and stoppages survive — and the artifact says so in
`filter_note`.

## 02 segment

Two tiers, one artifact shape, distinguished by `has_mask`.

`sam` sends `play.mp4` to the box and runs SAM 3.1 Multiplex in one-minute chunks
with a second of overlap; the state holds every frame it is propagating, so a
55-minute cut cannot go in as one call. Ids are re-stitched across the seam by
IoU on the overlapping frames, which is reliable because the same instance is
genuinely in both.

`detect` runs a torchvision RetinaNet plus the IoU and velocity tracker in
`lab/detect.py`. Roughly 0.35× realtime at 12.5 fps on Apple silicon.

The tracker is deliberately timid about identity: an association that is not
obvious starts a new track. A broken track costs some observed time; a wrong
merge fabricates a sprint between two people.

## 03 calibrate

**survey** — four or more marked pitch landmarks, a normalised DLT homography,
and a leave-one-out reprojection error in metres. Five points minimum for that
number to mean anything; with four it is fitting error wearing a disguise, and
the artifact says so. Tagged `measured`.

**stature** — no landmarks. Under a pinhole camera looking at a plane, the image
height of a fixed-height object is linear in image row, so a robust fit through
(foot row, box height) recovers metres per pixel as a function of row. Tagged
`modelled`, with its relative error published.

There is deliberately no third path that fits a homography from detected lines
and calls it measured. That was tried in the predecessor project: the fit
reported 0.13 m RMS and was 23 m out against ground truth, because
self-consistency is not accuracy.

## 04 pose

A 55-minute cut holds around 1.8 million player crops. Posing all of them would
take days to answer a question nobody asked.

So this stage first finds the efforts from the pitch-space tracks — sprints,
accelerations above 2 m/s², braking below −2.5 m/s², turns over 45° — then poses
only those windows at full frame rate, quota'd so one enormous sprint does not
crowd out every turn in the match. RTMPose-x, Halpe-26, which carries heel and
big toe.

## 05 identify

Six crops per track, spread across its life, biggest and most confident first,
tiled into one montage. The model answers kit colour, keeper or not, squad
number, and a name only if it positively recognises the person.

Merging is by (team, number) and nothing else. A proposed name is confirmed
against the operator's team sheet, or accepted only on agreement across two or
more crops; otherwise it is recorded as a candidate and the track stays
anonymous. Tracks with no readable number stay separate and say why.

Confirmed names go to Wikipedia and Wikidata for a portrait, date of birth,
stature, mass, position and club. `KLAB_OFFLINE=1` disables all of it.

Without a reachable model, teams are recovered locally by two-means on torso
colour — the spatial metrics need to know who the opponents are — and numbers,
names and portraits are unavailable.

## 06 metrics

The catalogue, per person. Position is low-passed at 2 Hz before differentiation,
which keeps every acceleration a human can produce and removes the box jitter
that would otherwise read as 40 m/s².

Observation-time gates withhold rather than extrapolate:

| metric | needs |
|---|---|
| `v_max` | 120 s observed |
| `tau` and the force-velocity profile | 60 s, and one acceleration from near rest with r² ≥ 0.9 |
| `d_capacity` | 5 braking efforts |
| `cod_deficit` | 8 turns and 90 s |
| per-90 rates | 300 s |

Below the gate the value is `null` with the reason attached, which the UI shows
on hover and in a list under each profile.

## 07 profiles

Ceilings pool by taking the best observation across matches; rates pool by an
observation-weighted mean; observed minutes sum. Linking is by name, or by squad
number within one club — number seven exists everywhere. Anything else stays its
own profile, flagged `unlinked`.

Confidence is stated, not implied: high needs three matches and 270 minutes.

## 08 finance

A valuation model, not a valuation. The footage contributes the physical index
and the risk terms; the league base, age curve, position multipliers, elasticity,
discount rate and wage ratio are assumptions, and all of them are controls.

The output worth trusting is the ordering, not the level. If the model says
closing this player's braking deficit is worth four times closing their top-speed
gap, that survives being wrong about the base.

## 09 training

Quality scores from the driver metrics, ranked by need and biased by position,
top three plus readiness monitoring. Protocols are selected for those qualities
from `knowledge/protocols.json`, each naming the equipment that prescribes it and
the equipment that confirms it, from `knowledge/hpx_lab.json`.

Protocols whose equipment the lab does not own appear **blocked**, with the
capital cost of unblocking them. That is deliberate: the training plan doubles as
the argument for the next purchase rather than sitting beside it.

Targets move each driver halfway to the 90th-percentile anchor. Modest on
purpose — a twelve-week block that moves a metric halfway to elite is an
excellent block, and a target nobody hits makes the whole plan noise.
