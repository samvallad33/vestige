# Eugene Gendlin's Focusing and Implicit Cognition in Vestige

Vestige integrates core operational principles from philosopher and psychologist **Eugene T. Gendlin** (`Focusing`, *Experiencing and the Creation of Meaning*, *A Process Model*, and *Thinking at the Edge*), the **Wisconsin Experiencing (EXP) Scale** co-authored with Marjorie H. Klein, Philippa Mathieu-Coughlan, and Donald J. Kiesler, and closely related work by Carl Rogers, Mary Hendricks-Gendlin, Ann Weiser Cornell, Barbara McGavin, Akira Ikemi, Claire Petitmengin, Francisco Varela, Michael Polanyi, Hubert Dreyfus, Terry Winograd, Peter Levine, Martin Conway, and Endel Tulving.

Unlike metaphor-only psychology adaptations, Vestige implements these findings deterministically over **exact Strata handles, append-only edges, concrete evidence facets, labile anchors, and execution receipts**, with zero embeddings, zero vectors, and zero LLM runtime guessing.

Following Vestige's epistemic boundary convention in [The Science](SCIENCE.md), these mappings are **Inspired by** Gendlin's Focusing/TAE/EXP research and empirical cognitive psychology, realized through **Engineering** graph operations and deterministic **Heuristic** triage thresholds. Vestige never claims to model biological phenomenology directly.

---

## 1. Why AI Agents Suffer the Exact Failure Modes Gendlin Diagnosed

Across Gendlin's philosophical and clinical corpus, five failure modes predictably derail reasoning systems trapped inside what he termed the **unit model** (`Implicit Precision`, 2012):

1. **Premature Closure on Quick Conceptual Labels**
   In *Focusing* (1981, pp. 36-37) and *An Introduction to Focusing: Six Steps*, Gendlin warns against accepting fast intellectual explanations that leave the underlying blockage unchanged: *"If you get a quick answer without a shift in the felt sense, just let that kind of answer go by."*
   Modern LLM evaluation confirms this computationally: **Handler, Bedi, & Shah (2026)** (*Quantifying and Mitigating Premature Closure in Frontier LLMs*, `arXiv:2605.15000`) measured **53-82% baseline false-action rates** under uncertainty when models committed to plausible guesses instead of clarifying or abstaining, while **Shahgir et al. (2026)** (`arXiv:2604.02486`) showed models overriding fine perceptual evidence in favor of rigid linguistic semantic anchors.

2. **Structure-Bound Stopped Processes ("Leafing")**
   In *A Process Model* (1997, Ch. II-III) and *A Theory of Personality Change* (1964), Gendlin models what happens when an organism's implied next step does not occur in its environment: the process **stops** and generates repetitive first-bit loops he calls **reiteration / leafing**, collapsing into a **"process-skipping hard structure"**. Coding agents exhibit this verbatim whenever they retry an unchanged failing command without reading `--help` or causal lineage.

3. **Severing Rules from Crossed Context ("Unit Model Severance")**
   In *Crossing and Dipping: Some Terms for Approaching the Interface Between Natural Understanding and Logical Formulation* (*Minds and Machines*, 1995), Gendlin analyzed computer systems as **"rump-systems"** whose extracted explicit rules have been severed from the multi-dimensional experiential crossing that originally disciplined them. Without a mechanism to reconnect explicit rules to a concrete environment that **talks back** (*The Responsive Order*, 1997), systems freeze stale rules or hallucinate rule compliance.

4. **Working-Memory Saturation from Unfulfilled Threads (Zeigarnik Intrusion)**
   Unclosed errors, unresolved conflicts, and pending intentions compete continuously for working attention. **Masicampo & Baumeister (2011)** (*Consider it done!*, *Journal of Personality and Social Psychology*) and **Klein & Boals (2001)** demonstrated experimentally that unfulfilled goals cause intrusive interference across unrelated executive tasks, and that structured externalization neutralizes that interference without requiring immediate task completion or suppression.

5. **Verification Without Enforcement (Low EXP Process Flattening)**
   Across **Klein, Mathieu, Gendlin, & Kiesler (1969/1986)** and **Hendricks (2001/2002)**'s 89-study review, outcome improvement concentrates specifically in **EXP Stage 5-7 episodes** (problem-anchored inward testing followed by an integrative felt shift), whereas **Sachse (1990)** analyzed 1,520 process triplets showing flattening responses derail deepening 73% of the time. **Wang (2026)** (*Why LLM Agents Collapse Without Oversight*, `arXiv:2609.15293`) identified the computational counterpart: an **enforcement gap** where reflection detects an anomaly (`p_d > 0`) yet proceeds into faulty execution anyway (`p_e ~ 0`).

---

## 2. Theoretical Foundations and Vestige Module Mapping

Every mechanism in `crates/vestige-core/src/focusing.rs` and `session(action="status", view="focusing")` corresponds directly to primary research findings:

| Theoretical Principle & Primary Researchers | Operational Mechanism in Literature | Exact Deterministic Realization in Vestige |
| :--- | :--- | :--- |
| **Clearing a Space** (Gendlin 1981; Zimring 1974-1990; Klagsbrun et al. 2010; Grindler Katonah 2012; Takasawa 2020) + **Plan Externalization** (Masicampo & Baumeister 2011; Grinschgl et al. 2021/2023) + **Titration** (Levine 2015) | Inventory unresolved stressors/goals externally at a regulated distance in bounded slices to stop Zeigarnik intrusion without suppressing or overwriting history. | `clear_a_space` (`focusing.rs`) partitions unclosed items into four `ConcernKind` buckets up to `titration_cap`, computing `clear_space_ratio_bps` without suppressing or mutating any Strata record. |
| **Parts vs. Felt Cruxes & Untangling** (Ann Weiser Cornell & Barbara McGavin, Inner Relationship Focusing Tips #499, #1000, #1003, #1004) | Separate repeating protective strategies ("parts") and polarized rule collisions ("tangles") from open holistic felt cruxes; re-frame into observer stance preserving both protective invariants. | `ConcernKind::StoppedProcess` and `ConcernKind::TangleConflict` stay distinct from `ConcernKind::OpenFeltCrux`; `untangle_conflict` synthesizes non-erasing scoped boundaries across conflicting handles. |
| **Direct Reference & 6-Movement Zig-Zag Resonance** (Gendlin 1962 *ECM* pp. 91-110; Gendlin 1997 *Responsive Order*; Ikemi 2025 `focusing-alpha` vs `focusing-beta`) + **TAE Steps 1-5** (Gendlin & Hendricks 2004) | Use a non-descriptive pointer (`DirectReferent`), reject standard inadequate phrasing explicitly (Step 3), and check fit against concrete facets that can **talk back** before accepting a resolution. | `FocusingProcess` enforces `DirectReferent` anchoring, tracks `rejected_handles`, blocks reuse of rejected wording (`ReusedRejectedHandle`), and refuses `FeltShift` whenever no supporting facet exists or any unresolved facet `TalksBack`. |
| **TAE Facet Crossing & Inherent Middle** (Gendlin & Hendricks 2004 TAE Steps 6-12; Gendlin 1995 *Crossing*; Polanyi 1966; Chuma et al. 2026 `arXiv:2610.16102`) | Cross real concrete instances ("facets") asymmetrically (`A seen through B`) to surface exact shared structural witnesses and articulate why two principles inherently connect. | `cross_facets` computes deterministic intersection over exact `witness_handles` (zero fuzzy string matching) and pairs with GhostLink's zero-vector `propose -> open -> weave` discipline. |
| **Carrying Forward & Retroactive Time** (Gendlin *A Process Model* Ch. IV-A & pp. 72-73 `theta`-chain; Tulving 1982 *Synergistic Ecphory*; Conway 2005 *Working Self*) | Occurring changes the implying itself AND retroactively shifts how prior events function without altering original facts. | `carry_forward`, `Modification::Explicate`, `RelationshipType::Explicates`, and `StateTransitionReason::FeltShift` add append-only explication and closure edges tied to an execution receipt. |
| **Experiencing (EXP) Scale Stages 1-7** (Klein, Mathieu, Gendlin & Kiesler 1969/1986; Hendricks 2001/2002; Sachse 1990; Petitmengin 2006/2007) | Classify depth from detached Stage 1-2 claims and event-bound Stage 3 loops up to purposeful Focusing (Stage 5), verified Felt Shift (Stage 6), and wide springboard integration (Stage 7). | `assess_exp_stage` scores structural graph evidence (`StructuralProcessEvidence`: handle anchors, crux definition, facet count, talk-back checks, repeat loop count, execution receipts), flagging `premature_closure_risk` and `structure_bound_loop` with a concrete deepening step. |
| **Implicit Background & Breakdowns** (Dreyfus 2007; Winograd & Flores 1986) | Static symbolic rule lists fail cross-context frame shifts unless breakdowns interrupt mechanical repetition and re-ground in live situational constraints. | `kernel_registry` Anchor Watch drift (`Labile`), stopped-loop detection, and `build_focusing_inventory` surface structural breakdowns on demand before edits proceed. |

---

## 3. Why Zero-Vector Determinism Beats Embedding Heuristics for Focusing

Gendlin explicitly warned against replacing implicit precision with reified static representations (`gol_2240.html`). Using dense vectors or cosine similarity to "detect a felt sense" contradicts Gendlin's own critique: embeddings flatten unverified analogies and exact failures into a single continuous geometry, causing false resonance between topically related but causally unrelated records.

Vestige avoids that trap by restricting every Focusing check to verifiable graph primitives:

- **Direct Reference without Semantic Ambiguity**: A `DirectReferent` binds to a hash-chained Strata ID or file anchor (`mem-...`, `fail-...`, `file:...`), never a fuzzy topic cluster.
- **Falsifiable Talk-Back (`Responsive Order`)**: An `EvidenceFacet` confirms or resists fit via explicit boolean test/file witnesses (`supports`, `reconciled`), directly eliminating quick statistical hallucinations (`arXiv:2605.15000`).
- **Auditable EXP Classification**: `assess_exp_stage` never parses prose adjectives for insight theater; it verifies whether the memory carries concrete handle anchors, resolved counter-evidence facets, non-looping progression, and an on-log execution receipt.

---

## 4. Using the Focusing View via MCP

Call the existing `session` tool with `action="status"` and `view="focusing"`:

```json
{
  "name": "session",
  "arguments": {
    "action": "status",
    "view": "focusing",
    "all_scopes": true,
    "limit": 8
  }
}
```

Returned fields and parameters:

- `scope` / `all_scopes` / `limit`: defaults to `"user"` scope when `all_scopes` is `false` (matching `stats`), or aggregates every scope when `all_scopes` is `true`; `limit` sets the titration cap (`default 8`, `1..=50`). Edge adjacency is indexed in a single `O(V + E)` batch pass via `Storage::get_all_connections()`.
- `clearingSpace`: titrated `ParkedConcern` list covering `stopped_process`, `tangle_conflict`, `open_felt_crux`, and `dormant_intention`, `lead_crux` naming the highest-priority actionable concern on both `session(action="start")` and `session(action="status", view="focusing")`, `clear_space_ratio_bps` from `0` to `10000`, and `space_saturated` readiness indicator. Retiring, closing, or suppressing a conflicting counterpart via `curate(action="suppress")` automatically untangles its surviving partner in live memory and across restarts, persisted Strata `corrects` tension edges survive process restarts, and `reopened` links resurface regressed fixes while parking the reopened failure as a `stopped_process`.
- `focusingProcesses`: live diagnostic summaries of every open `FocusingProcess` stored in `kernel-runtime.json`, reporting `state`, `cleared_space_ratio_bps`, `referent_handle`, `anchor_instance`, `crux_tension`, `active_handle`, `rejected_handles` with recorded rejection reasons, and attached concrete `facets`.
- `curate(action="focus", params={...})`: explicit six-movement Focusing state-machine driver inside the canonical `curate` tool, supporting `mode` values `open`, `propose_handle`, `reject_handle`, `attach_facet`, `cross_facets`, `untangle`, `carry_forward`, and `status`. Calling `carry_forward` verifies positive facet resonance and zero unresolved talk-back, persists the carried-forward decision with an execution receipt tag and `closes` edge, and applies `Modification::Explicate`, `RelationshipType::Explicates`, and `StateTransitionReason::FeltShift` during reconsolidation.
- `expSummary`: unresolved-first audit over EXP Stages 1-7 (so active stoppages, tangles, reopened fixes, and unverified closures are never starved by newer settled rules), reporting `prematureClosureCount` (blocking receipt fraud from bare `supersedes` or outgoing `evidence_of` links), `structureBoundLoopCount` (capping repeated unclosed failure loops at EXP Stage 3), `enforcementGapCount` (live `audit_verdict_ignored` detection when unverified decisions are asserted under open `OVERDUE`/`operator-stop` debt), `focusingAlphaCount`, and `deepeningQueue` listing exact handles and deterministic next calls.
- **Stop-Gate Runtime Authority**: `cognitive_kernel::audit_stop_output` (invoked on `Stop` and `SubagentStop` hooks) enforces `[FOCUSING-TANGLE]` using `untangle_conflict`, blocking turn completion whenever an un-superseded `HoldConflict` tangle remains unresolved in the active store.
- `claimBoundary`: explicit verification boundary disclosure.

---

## 5. Primary References

- Gendlin, E. T. (1962/1997). *Experiencing and the Creation of Meaning*. Free Press / Northwestern University Press.
- Gendlin, E. T. (1964). *A theory of personality change*. In P. Worchel & D. Byrne (Eds.), *Personality change*, Wiley.
- Gendlin, E. T. (1981). *Focusing* (2nd ed.). Bantam Books; and *An Introduction to Focusing: Six Steps* (`focusing.org/gendlin/docs/gol_2234.html`).
- Gendlin, E. T. (1995). *Crossing and dipping: some terms for approaching the interface between natural understanding and logical formulation*. *Minds and Machines*, 5(4), 547-560.
- Gendlin, E. T. (1997). *The responsive order: A new empiricism*. *Man and World*, 30(3), 383-411.
- Gendlin, E. T. (1997/2017). *A Process Model*. Northwestern University Press.
- Gendlin, E. T. (2012). *Implicit precision*. In Z. Radman (Ed.), *Knowing without thinking*, Palgrave Macmillan.
- Gendlin, E. T., & Hendricks, M. (2004). *Thinking at the Edge (TAE) Steps*. *The Folio*, 19(1), 12-24.
- Klein, M. H., Mathieu, P. L., Gendlin, E. T., & Kiesler, D. J. (1969). *The Experiencing Scale: A Research and Training Manual, Vol. 1*; and Klein, Mathieu-Coughlan, & Kiesler (1986), in L. S. Greenberg & W. M. Pinsof (Eds.), *The Psychotherapeutic Process: A Research Handbook*, Guilford Press.
- Rogers, C. R. (1958). *A process conception of psychotherapy*. *American Psychologist*, 13(4), 142-149; Rogers, Gendlin, Kiesler, & Truax (1967), *The Therapeutic Relationship and Its Impact*.
- Hendricks, M. (2002). *Focusing-Oriented/Experiential Psychotherapy*. In D. J. Cain & J. Seeman (Eds.), *Humanistic Psychotherapies: Handbook of Research and Practice*, APA, pp. 221-251.
- Cornell, A. W., & McGavin, B. Inner Relationship Focusing & Untangling (`focusingresources.com`).
- Ikemi, A. (2014). *Combodying*; Ikemi (2025). *Focusing-alpha and focusing-beta*. *Person-Centered & Experiential Psychotherapies*.
- Petitmengin, C. (2006/2007). *Describing one's subjective experience in the second person*; *Towards the source of thoughts*.
- Polanyi, M. (1966). *The Tacit Dimension*; Chuma et al. (2026), *Where Polanyi Meets Galois*, `arXiv:2610.16102`.
- Dreyfus, H. L. (2007). *Why Heideggerian AI failed and how fixing it would require making it more Heideggerian*; Winograd & Flores (1986), *Understanding Computers and Cognition*.
- Payne, P., Levine, P. A., & Crane-Godreau, M. A. (2015). *Somatic experiencing*. *Frontiers in Psychology*, 6:93.
- Conway, M. A., & Pleydell-Pearce, C. W. (2000). *The construction of autobiographical memories in the self-memory system*; Tulving, E. (1982). *Synergistic ecphory in recall and recognition*.
- Masicampo, E. J., & Baumeister, R. F. (2011). *Consider it done! Plan making can eliminate the cognitive effects of unfulfilled goals*. *JPSP*, 101(4), 667-683; Klein & Boals (2001).
- Handler, R., Bedi, S., & Shah, N. H. (2026). *Quantifying and Mitigating Premature Closure in Frontier LLMs*, `arXiv:2605.15000`.
- Shahgir, H. S., Chen, X., Fu, Y., & Shayegani, E. (2026). *VLMs Need Words: Vision Language Models Ignore Visual Detail In Favor of Semantic Anchors*, `arXiv:2604.02486`.
- Wang, Y. (2026). *Why LLM Agents Collapse Without Oversight: The Enforcement Gap*, `arXiv:2609.15293`.
- Grindler Katonah, D. (2012). *Research on Clearing a Space*, *The Folio*, 23(1); Takasawa, K. (2020), *Person-Centered & Experiential Psychotherapies*.
