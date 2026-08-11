# KINESIS Performance Lab

Match video in. Measured players, a priced book, and a training week the lab can
run out.

Built for the HPX performance lab. It is an operator tool, not a demo: dense
tables, no narration, and every number carries where it came from.

```
klab add ~/footage/atlas          register the matches
klab run all                      the pipeline
klab serve                        the UI, http://127.0.0.1:8330
```

---

## What it does

**Matches.** Point it at full broadcasts — two hours, several of them. Nothing
is decoded on registration.

**Live play only.** A video-language model reads the footage first and keeps the
match: stoppages, replays, studio, crowd and graphics are cut. This is not just a
cost saving. Replays are usually slow motion and often a second camera, so
measuring speed on them would be wrong rather than merely wasteful.

**Players and ball.** SAM 3.1 on the cut, from the concept prompts `soccer
player` and `soccer ball`, with joint multi-object tracking. A torchvision
fallback tier runs anywhere.

**Metres, not pixels.** Mark four pitch landmarks once per camera and every
distance is measured. Skip it and the tool recovers a scale from apparent player
height, tags everything downstream `modelled`, and says so on screen.

**Who they are.** The model reads kit, squad number and face off player crops.
A proposed name is confirmed against the team sheet or a public source before it
becomes an identification — otherwise the track stays anonymous. Confirmed names
get a portrait, date of birth, stature and mass from Wikipedia and Wikidata,
which moves three inputs out of guesswork, age above all.

**How they move.** Skeletons on the effort windows — sprints, hard
accelerations, braking, turns — which is one to two percent of the crops and
where every joint-angle metric actually lives. Out come speed, the acceleration
time constant and the sprint force-velocity profile, braking capacity against
entry speed, change-of-direction deficit and turn-side asymmetry, joint angles
and angular velocities, and relative position and velocity against opponents.

**What they are worth.** A transparent valuation from the physical index, age
and position, with every assumption a live control.

**What to do about it.** A twelve-week block built from the deficits, where each
protocol names the instrument that prescribes it and the instrument that
confirms it — drawn from the lab's own equipment menu. Protocols the lab cannot
yet run appear blocked, with the cost of unblocking them.

---

## The rule about numbers

Every published value carries one of three tags, and they never look alike on
screen:

| tag | meaning |
|---|---|
| **measured** | read off the footage |
| **derived** | computed from measured quantities by the stated formula |
| **modelled** | an assumption, and a control the operator can move |

A metric the footage cannot support is written as **null with a reason**, not
estimated and not omitted. Thirty seconds of a player does not contain a maximum
speed, and the tool says that rather than reporting the fastest thing it saw.

---

## Install

```bash
brew install ffmpeg
pip install -r requirements.txt
./klab doctor
```

`doctor` prints what works and what does not, including the GPU box.

`klab` finds a Python with the dependencies; override with `KLAB_PYTHON`.

### The GPU box

The heavy models run on an RTX PRO 6000 Blackwell reached over Tailscale. It is
Windows, non-administrator, no WSL — so there is no vLLM and no docker, and the
tool ships a worker to it instead and holds an SSH session with the worker's port
forwarded.

```bash
klab gpu install       # pip the worker's dependencies onto the box
klab gpu serve         # hold the session; leave this running
klab gpu status        # GPU, and commit headroom, which is the real ceiling
```

Without it the pipeline still runs, in a documented degraded mode: the relevance
filter falls back to a pitch-visibility prefilter, teams come from shirt colour
computed locally, and squad numbers, names and portraits are unavailable. Every
artifact says which mode produced it.

`docs/MODELS.md` covers the model choices and the Windows commit-charge ceiling
that drives them.

---

## The pipeline

| stage | what it does |
|---|---|
| `ingest` | probe and register; nothing decoded |
| `relevance` | video model keeps live play, cuts the rest, publishes the segment map |
| `segment` | SAM 3.1 or the detector tier: players and ball, with identity held in time |
| `calibrate` | survey homography, or a stature-derived scale that is tagged modelled |
| `pose` | RTMPose Halpe-26 on the effort windows |
| `identify` | team, squad number, name, portrait |
| `metrics` | the catalogue, per person, per match |
| `profiles` | pooled across matches: ceilings take the best, rates the weighted mean |
| `finance` | the valuation model |
| `training` | the personalised block |

Stages are restartable and each writes exactly one artifact under `store/`.
`klab run <match> --stages segment,pose` re-runs a subset.

---

## Check it without footage

```bash
python tests/selftest.py
```

52 checks: synthetic movement with known answers through the metric engine, the
tracker through occlusion and cuts, a homography round-trip, and the valuation
and prescription logic. A sprint with a known time constant has to come back out
with that time constant.

---

## Layout

```
lab/
  schema.py      the metric catalogue: one vocabulary for pipeline, store and UI
  kinematics.py  the movement maths
  detect.py      the fallback detector and the tracker both tiers share
  lookup.py      Wikipedia and Wikidata
  remote.py      the GPU box
  stages/        the pipeline above
  knowledge/     hpx_lab.json (the equipment menu), protocols.json (the library)
remote/          worker.py, scp'd to the box
web/             the UI: no build step, no framework
store/           artifacts; git-ignored
docs/            MODELS.md, PIPELINE.md, HPX-LAB.md
```

The simulator, the pitch deck and the asset-intelligence front end live in
[kinesis-alpha](https://github.com/lahpm092/kinesis-alpha). This repository is
the lab tool only.

---

## What it cannot do

Stated here rather than discovered later:

- **Frontal-plane joint angles.** Knee valgus at the plant step needs a second
  camera or a known camera pose. One broadcast camera has neither, so those
  metrics are always null.
- **Absolute pitch coordinates without a survey.** Distances and speeds survive
  the stature fallback; positions on a pitch map do not.
- **Age, mass, stature.** Not visible to a camera. Public source when the player
  is named, assumption otherwise, and the force-velocity profile inherits the tag.
- **A ceiling from a short look.** Observation-time gates withhold `v_max` under
  two minutes, per-90 rates under five, and the braking slope under five braking
  efforts.
- **Coaching.** The block is a starting point for a coach, and says so on every
  plan it prints.
