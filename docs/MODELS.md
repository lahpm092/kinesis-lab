# Which models, and why

Three model choices carry this tool. Each one was made against the constraint
that actually binds: one RTX PRO 6000 Blackwell, 96 GB, reached over Tailscale,
running **Windows** with a **non-administrator** account and **no WSL**.

That last part rules out more than it sounds like. There is no vLLM (no native
Windows build), no SGLang, no docker, no system package manager. What there is:
a portable CPython 3.12 at `C:\pytools\tools\python.exe` with torch 2.11+cu128,
and pip.

---

## Video-language model: Qwen3-VL (8B by default, 30B-A3B for hard reading)

Used for two jobs: the relevance filter that finds live play in a broadcast, and
reading kit, squad number and face on a player crop.

**The default is the 8B.** It is what this box has been proven on: 17 s to load
at 4-bit, about 6 GB resident, and **2.8 s per 8-second window** on the relevance
filter, which labelled every window of both test matches correctly — including a
night panorama under floodlights. A seven-way label on a four-frame contact sheet
does not need a frontier model. See `docs/RESULTS.md`.

**Set `KLAB_VLM=Qwen/Qwen3-VL-30B-A3B-Instruct` for the harder job**: reading a
20-pixel squad number off a broadcast crop, where capacity earns its keep.

**Why the Qwen3-VL family, and why the 30B is the MoE rather than a dense
model.**

- It is a sparse mixture of experts: about 30B total parameters, about 3B
  active per token. That ratio is the whole argument. The relevance filter makes
  one call per 8 seconds of footage — roughly 900 calls for a two-hour match —
  and a dense 32B model would turn a working day into a weekend.
- Qwen3-VL's text-timestamp alignment was built for exactly this: locating
  events in time rather than describing a video in general. The
  [technical report](https://arxiv.org/pdf/2511.21631) reports the 8B variant
  matching Qwen2.5-VL-72B on video, and the 235B flagship level with Gemini 2.5
  Pro and GPT-5 on the standard video benchmarks.
- Official FP8 checkpoints exist, and the 30B-A3B sits in the size class that
  fits on one card with room for a long KV cache.

**What we run instead of FP8, and why.** 4-bit NF4 through bitsandbytes. Not to
save VRAM — there are 96 GB of it — but because on Windows under WDDM every byte
of CUDA allocation is backed one-to-one by the commit charge, which is physical
RAM plus pagefile. That box has 63 GB of RAM and a 4 GB system-managed pagefile,
so cumulative GPU allocation dies somewhere around 52-67 GB while `nvidia-smi`
still cheerfully reports 90 GB free. A bf16 30B model plus KV cache walks
straight into it. 4-bit lands near 18 GB and leaves the headroom where it is
useful.

`klab doctor` prints commit headroom, not just VRAM, for this reason.

**The alternatives, and why not.**

| model | why not |
|---|---|
| Qwen3-VL-235B-A22B | best open video model there is, and roughly 120 GB at 4-bit. Not on one card, not under this commit limit. |
| InternVL3.5-78B | [leading on LVBench and comparable to GPT-5 overall](https://arxiv.org/html/2508.18265v1), but dense: per-call latency an order of magnitude worse for a job that is 900 calls long. |
| GLM-4.6V | credible and current; no advantage over Qwen3-VL here, and weaker tooling for timestamped video. |
| Llama 4 Scout | 10M context is irrelevant to a filter that reads four frames at a time. |

**If the box's administrator enables WSL2**, serve the FP8 checkpoint through
vLLM instead and point `KLAB_VLM_ENDPOINT` at it. Same model, several times the
throughput. The client already prefers an endpoint when one exists.

---

## Segmentation and tracking: SAM 3.1 (Multiplex)

Used to find every player and the ball on the live-play cut, and to hold their
identity through it.

**Why.** SAM 3 was the first of the family to take a concept prompt — a short
noun phrase like `"soccer player"` — and return every matching instance at once
with a stable id, rather than one object per prompt. That is exactly the shape
of this problem: 22 players and a ball, none of them clicked on by a human.
[SAM 3.1](https://ai.meta.com/blog/segment-anything-model-3/), released
27 March 2026, added the Multiplex checkpoint, a shared-memory approach to joint
multi-object tracking that is materially faster at the same accuracy — which
matters when the input is 55 minutes rather than a clip.

**Cost.** Weights are gated on Hugging Face and there is no `transformers`
integration; it installs from
[the repo](https://github.com/facebookresearch/sam3). Request access, `hf auth
login`, then `pip install -e ./sam3` on the box.

**The fallback tier.** `--tier detect`: a torchvision RetinaNet plus the IoU and
velocity tracker in `lab/detect.py`. Boxes, no masks, and it runs on a laptop.
Artifacts carry `has_mask` so consumers know which they got. Masks buy a better
ground-contact point and nothing else downstream depends on them.

---

## Pose: RTMPose-x, Halpe-26

Used on the effort windows only — sprints, hard accelerations, braking, turns —
which is one to two percent of the player crops in a match and where every
joint-angle metric in the catalogue actually lives.

**Why Halpe-26 rather than COCO-17.** It carries heel and big toe. Foot contact
is the difference between a stride estimate and a guess, and contact ratio is
one of the few gait terms a single broadcast camera can support at all.

**Why RTMPose.** It runs on ONNX Runtime, so the same code path works on the
Mac's CPU and on the box's GPU, and the accuracy/latency curve is the best
available at this input size. Measured on Apple silicon in the predecessor
project: RTMPose-m at 34 ms/box, RTMPose-l at 101, RTMPose-x at 146. The tool
defaults to `-x` and takes the time, because the whole point of restricting pose
to effort windows is that you can afford the good model where it matters.

---

## What no model here can do

Stated plainly, because the metrics that depend on these are written as null
rather than estimated:

- **Frontal-plane joint angles.** Knee valgus at the plant step of a turn needs
  a second camera or a known camera pose. One broadcast camera has neither.
- **Absolute pitch coordinates without a survey.** See `s03_calibrate`: without
  marked landmarks the tool recovers a local metres-per-pixel scale from
  apparent player height and tags everything downstream `modelled`.
- **Age, mass and stature.** Not visible. They come from a public source when
  the player is named, and are assumptions otherwise. The sprint force-velocity
  profile inherits that tag.
- **Anything in a slow-motion replay.** Which is why the relevance filter runs
  first, and why running it without the video model is flagged loudly in the
  artifact.
