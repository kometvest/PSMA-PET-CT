# Kickoff package for Dr. Il Minn

Send this together with the 3-page project summary (PDF). Aim for one 30-minute call before September 25.

## Email draft

**Subject:** 30 minutes this week? Federated AI project on PSMA PET (EAGLE capstone)

Dear Dr. Minn,

I hope you're doing well. I'm starting my EAGLE capstone and would really value your eye on it before I lock the design on September 25.

In short, I want to test whether federated learning helps a lesion-segmentation model cope with scans from scanners and tracers it hasn't seen before. The data is the public PSMA-PET-CT-Lesions collection on TCIA (597 studies from LMU Munich). Because it comes from a single hospital, I'm treating each scanner-and-tracer combination as a simulated "site," and I'll say that plainly in every write-up. The attached 3-page summary has the full plan.

The code already runs end to end on synthetic data, and I'm now auditing the real metadata. There are four things I'd love your view on:

1. In multi-center PSMA PET research, how much do scanner and tracer differences matter compared with differences between the hospitals themselves?
2. Is lesion segmentation a meaningful task here? Or is there another endpoint that better reflects a real bottleneck in PSMA theranostics?
3. Would treating scanner/tracer combinations as simulated clients teach us anything real about cross-site heterogeneity?
4. If I have first results in mid-October, could you suggest 3–5 people in nuclear medicine, imaging AI, or radiology who would be willing to review the setup critically?

Would 30 minutes sometime this week work for you? I'm happy to fit around your schedule, and I can be flexible with the time difference.

Thank you so much,
Minseo

## What to bring to the call

- The 3-page summary and the architecture figure
- `data/audit/AUDIT.md`: the real scanner × tracer table, if the audit has finished
- 3–4 MIP preview images from real studies, if the sample conversion has finished
- The go/no-go table from `PROJECT_FREEZE_v0.1.md`

## Take notes against these, so the answers can freeze the design

| Question | His answer | Decision it changes |
|---|---|---|
| Scanner/tracer vs. hospital effects | | Keep PSMA, or pivot to PI-CAI |
| Is segmentation the right endpoint? | | Task (decision 2) |
| Is the simulated-client framing valid? | | How we present the results |
| Reviewer names | | Expert evaluation in Oct–Nov |
| Anything missing clinically (uptake time, PSA, prior therapy)? | | Future work vs. now |

## Expert review form (for the 3–5 reviewers, October–November)

We are asking reviewers to judge whether the *setup* reflects reality, not to rate the AI. Scale: 1 (not at all) to 5 (fully).

| # | Dimension | Question | 1–5 | Comment |
|---|---|---|---|---|
| 1 | Realism of simulated heterogeneity | Do scanner × tracer domains capture the differences you see between real PSMA PET sites? | | |
| 2 | Relevance of the task | Is lesion segmentation on MIPs (and later in 3D) a task whose improvement would matter in practice? | | |
| 3 | Usefulness of the evaluation | Do Dice, false-positive and false-negative volume, and the unseen-domain test tell you what you'd want to know? | | |
| 4 | Missing clinical variables | What would you add before trusting the comparison (uptake time, injected activity, PSA, prior treatment, reconstruction)? | | |
| 5 | Barriers to real deployment | What would stop this from working across real hospitals (IT, legal, label standards, incentives)? | | |

Open questions:

- What surprised you in the results?
- If we could add one real second site, which kind would teach us the most?
