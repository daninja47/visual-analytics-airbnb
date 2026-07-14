# AI Prompt Appendix

This project was built in collaboration with Claude (Anthropic), used as an
interactive pair-programmer/research assistant throughout. This appendix logs the
key prompts, what the AI did in response, and where human judgment drove the
outcome instead.

---

### 1. "let's attend my visualization project, i uploaded the instructions... do a research for the dataset and suggest a plan"
**AI did:** Read the assignment rubric from the uploaded slide images, asked
clarifying questions (course context, domain preference, tech stack), then ran a
research subagent that searched the web for currently-available public datasets
matching a "public interest" domain, verifying real URLs and freshness rather than
relying on memorized/possibly-stale dataset info.
**Human judgment:** Selected "public interest topic" over an Ovalix-adjacent
dataset, and Python + Streamlit as the stack.

### 2. "the subject should relate to the 7 steps of machine learning"
**AI did:** Recognized this reframed the assignment from a descriptive dashboard
into an ML-pipeline-centric app, and asked clarifying questions about which
"7 steps" framework applied and what depth of interactivity was wanted.
**Human judgment:** Interrupted the clarifying-questions flow to share the actual
course slide instead of answering abstractly — a better information source than
guessing at a generic framework.

### 3. "can you read this slide of taxonomy?"
**AI did:** Transcribed the taxonomy table exactly (model family x pipeline stage
-> prescribed visualization type), then proposed using it as the literal design
spec for the app rather than choosing chart types independently.
**Human judgment:** This was the single highest-leverage moment in the project —
the taxonomy image, not the AI, is what fixed the actual visualization plan
(Tree Network, Confusion Matrix Evolution, ROC/cumulative-response/profit curves,
SHAP, hyperparameter-sweep heatmap all come directly from that table, not from AI
suggestion).

### 4. "Let's go with Classification Trees on the Airbnb dataset"
**AI did:** Proposed a specific target variable (`host_listings_count > 1`,
multi-listing/"commercial" host) tied back to the earlier city-regulator framing,
and a full plan mapping rubric sections to taxonomy stages, before writing any
code.
**Human judgment:** Chose the model family; approved the target framing.

### 5. "sounds good go ahead let's pick amsterdam if there's good data, if not go after nyc"
**AI did:** Verified Amsterdam's Inside Airbnb release was current (2026-06-15) and
adequately sized before committing to it, rather than assuming; scaffolded the
`uv` project, downloaded and inspected the real data (checking actual column names,
missingness, and target balance instead of assuming standard Inside Airbnb schema);
wrote and ran the EDA, feature engineering, model, and Streamlit app code
incrementally, verifying each stage (running scripts, reading generated figures,
running `streamlit.testing.v1.AppTest` and a headless-Playwright screenshot pass on
the live app) before moving to the next.
**Human judgment:** Implicit approval to proceed autonomously through the full
build; no further steering was needed because the taxonomy and target had already
been fixed.

---

## Where AI caught and fixed its own mistakes (worth surfacing)

- A SHAP summary plot was initially clipped on the right edge (colorbar label cut
  off) — caught by rendering and looking at the actual image, not by assuming the
  library call was correct, then fixed via explicit `plot_size` and
  `bbox_inches="tight"`.
- The in-app price histogram initially used the raw unclipped price scale, making
  it unreadable due to luxury-listing outliers (consistent with the same issue
  already fixed in the static EDA script) — caught by actually running the app in
  a headless browser and inspecting the screenshot, not just checking for Python
  exceptions.
- Leakage columns (`calculated_host_listings_count*`, `host_total_listings_count`)
  were identified and excluded proactively during feature engineering, before any
  model was trained, once their relationship to the target definition was noticed
  in the raw column list.

## Where human judgment was load-bearing (not delegable to AI)

- The course-specific taxonomy image — the actual visualization spec — could only
  come from the human, since it wasn't public information.
- The target variable's real-world meaning and policy framing (multi-listing host
  as an enforcement-relevant proxy, not just a numerically convenient binary label).
- City and dataset choice.
- Acceptance of each pipeline stage's output before proceeding, keeping the build
  aligned with the actual assignment rather than an AI-invented interpretation of it.
