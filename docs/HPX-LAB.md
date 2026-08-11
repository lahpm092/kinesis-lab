# HPX Performance Lab — equipment menu

Source: *HPX — Equipamiento del Performance Lab*, v3, consolidated list, input
for Phase 2 / CapEx. Extracted from `HPX-Equipamiento-Performance-Lab.pdf`.

This is the document the training stage prescribes against. Every protocol in
`lab/knowledge/protocols.json` names equipment from this list, both for the
instrument that delivers it and the instrument that confirms it. The machine
readable form is `lab/knowledge/hpx_lab.json`; this page is the human one.

Costs are planning estimates in USD from the source, not quotes. Several are
annual subscriptions. Mexico adds import duty and 16% VAT, roughly 20–30%.
Priority in the source: 🟢 core (Atlas pilot) · 🔵 differentiator · ⚪ advanced.
Conventional weights, racks, machines and cardio are explicitly excluded.

---

## 1. Biomechanics and motion capture

| item | main metric | prio | est. cost |
|---|---|---|---|
| Markerless mocap (Theia3D / KinaTrax) | 3D joint kinematics, angles, inter-segment and inter-athlete coordination | 🔵 | $40–80k |
| Inertial suit (Xsens MVN) | joint angles and accelerations on the field; coordination variability / entropy | 🟢 | $15–25k |
| High-speed cameras (240–1000 fps) | 2D kinematics of the technical gesture: angles, timing, sequencing | 🟢 | $10–20k |
| 2D video (Dartfish / Hudl), subscription | angles and timings by manual analysis | 🟢 | $1–5k |
| Marker-based optical (Vicon), lab only | 3D kinematics and kinetics, gold standard | ⚪ | $80–150k |

## 2. Strength, power and neuromuscular

| item | main metric | prio | est. cost |
|---|---|---|---|
| VALD ecosystem — ForceDecks + ForceFrame + NordBord + GroinBar + DynaMo, subscription | CMJ / RSI-mod, impulse, L/R asymmetry; isometric max force by group; eccentric hamstring and adductor force → injury risk | 🟢 | $40–70k |
| Velocity-based training (GymAware) | mean bar velocity, power, velocity loss → effective intensity | 🟢 | $6–12k |
| Flywheel / eccentric (Exxentric kBox Pro) | eccentric-concentric power and work | 🔵 | $5–12k |
| Robotic resistance and sprint (1080 Sprint) | force-velocity profile, power, resisted velocity | 🔵 | $25–35k |
| Isokinetic (Biodex / HUMAC), return to play | peak torque by angle, hamstring:quadriceps ratio | ⚪ | $60–90k |
| Surface EMG (Delsys Trigno) | muscle activation: amplitude, timing, co-contraction | ⚪ | $25–50k |

The five VALD instruments are one platform on one quote. `s08_finance.lab_cost`
counts that range once, not five times; the self-test checks it.

## 3. Speed, acceleration and linear power

| item | main metric | prio | est. cost |
|---|---|---|---|
| Timing gates (Freelap) | sprint times and velocity, acceleration by segment | 🟢 | $2–5k |
| Optojump (Microgate) | contact time, jump height, RSI, cadence, stride length | 🟢 | $8–15k |
| Speed radar (Stalker ATS) | velocity-time curve, acceleration, maximum speed | 🔵 | $2–4k |

## 4. External and internal load in the field

| item | main metric | prio | est. cost |
|---|---|---|---|
| GPS/GNSS (Catapult / STATSports), subscription | total and high-speed distance, accelerations/decelerations, PlayerLoad → ACWR | 🟢 | $50–100k |
| Team heart rate (Polar Team Pro) | HR, TRIMP, time in zones → internal load | 🟢 | $8–15k |
| Indoor local positioning (Kinexon) | position, velocity and load on an indoor court | 🔵 | $50–100k |
| Optical game tracking (SkillCorner / TrackMan), subscription | contextual spatio-temporal position; launch/club/ball data | 🔵 | $30–80k |

## 5. Physiology and metabolic

| item | main metric | prio | est. cost |
|---|---|---|---|
| Gas analyser (COSMED K5) | VO₂max, ventilatory thresholds, running economy, RER | 🔵 | $40–60k |
| Lactate (Lactate Scout) | blood lactate, lactate threshold | 🟢 | $0.5–1k |
| Body composition (InBody 770) | lean/fat mass, body water, segmental analysis | 🔵 | $30–50k |
| DEXA, via the clinical route | body composition and bone mineral density | ⚪ | $60–120k |
| Hydration refractometer | urine specific gravity | 🟢 | $0.1–0.5k |
| Muscle oxygenation NIRS (Moxy) | SmO₂, total haemoglobin | ⚪ | $2–6k |

## 6. Recovery, sleep and readiness

Precision instruments only; no consumer wearables.

| item | main metric | prio | est. cost |
|---|---|---|---|
| ECG chest strap (Polar H10) | HR and R-R intervals at ECG quality → HRV basis | 🟢 | $2–4k |
| HRV / load software (Kubios / Firstbeat) | rMSSD, SDNN, LF/HF, readiness, recovery | 🟢 | $10–20k |

## 7. Vision training and perception-action 🔵

The differentiator in the source document.

| item | main metric | prio | est. cost |
|---|---|---|---|
| Senaptec Sensory Station | 10 domains: dynamic acuity, contrast sensitivity, tracking, visuomotor reaction time, eye-hand coordination | 🔵 | $10–15k |
| NeuroTracker | 3D multiple-object tracking speed threshold | 🔵 | $3–8k |
| Eye tracking / Quiet Eye (Tobii / Pupil Labs) | fixations, gaze, Quiet Eye duration | 🔵 | $10–35k |
| Stroboscopic training (Senaptec Strobe) | training tool, no direct metric | 🟢 | $0.3–0.6k |
| Reaction lights (FitLight / BlazePod) | reaction time, decision speed, hit rate | 🟢 | $3–10k |
| Visuomotor reaction (Dynavision D2) | visuomotor reaction time, hits per minute | 🔵 | $8–15k |
| Sport-specific VR (Rezzil / WIN Reality) | anticipation, pattern recognition, decision quality | 🔵 | $5–20k |

## 8. Clinical and imaging

Mostly already in place through the clinical network.

| item | main metric | prio | est. cost |
|---|---|---|---|
| Portable musculoskeletal ultrasound | soft tissue imaging, injury status, repair tracking | 🟢 | $20–50k |
| MRI / imaging access (clinical network) | advanced diagnostic imaging | 🟢 | net-new $0 |

---

## Estimated investment, year one

Excluding compute and platform.

| phase | estimate |
|---|---|
| 🟢 core — Atlas pilot | ~$180–360k |
| 🔵 differentiator | +$200–400k |
| ⚪ advanced | +$250–450k |
| full ambition, year one | ~$630k–1.2M |

Notes from the source: add import duty and VAT of roughly 20–30% in Mexico;
distinguish CapEx from subscription (VALD, GPS, optical tracking, software); the
VALD ecosystem consolidates several lines into one platform and reduces cost and
redundancy; the clinical network avoids capital expenditure on medical imaging;
and the rule of thumb — start lean and add in phases, because the system operates
without every sensor.

---

## How the tool uses this

Each generated block lists, per protocol, the equipment that **prescribes** it
and the equipment that **confirms** it. Protocols whose required equipment is not
marked owned appear **blocked** with the capital cost of unblocking them, so a
player's training plan is also the specific argument for the next purchase.

Ownership is a checkbox in the Finance view, stored in `store/settings.json`. The
catalogue ships with everything unowned.
