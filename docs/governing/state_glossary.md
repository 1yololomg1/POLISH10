# State glossary

OD-04, Appendix A, approved 15 Sept. This file names each value, the rows that define it, and the user-facing wording where UXC2 or UXC9 gives one. It does not add values.

A `USER_DEFINED` curve carries this label wherever it appears, including the export: "User-mapped — not identified by POLISH".

Unit conversion is a recorded re-expression (OD-05). It never produces a `CHANGED` sample. Stored values stay as they are; the unit travels with the value.

CITED, OBSERVED and USER_DEFINED evidence are eligible for processing. PROPOSED and NO_MATCH are not (D34). Eligibility can still fail for family, unit, or role.

Wording not given by UXC2 or UXC9 was proposed 18 Nov 2026 and approved 3 Dec 2026 (D100). The window shows these words and keeps the code on hover.

## Where "refused" is recorded

Appendix A.2. It is not a sample status.

| Brief / register usage | Where it lives now |
|---|---|
| Brief §4.2 "Refused — a gap POLISH declined to fill" (display state) | Samples are `ABSENT`; the gap carries `gap_fill_outcome = REFUSED` plus a reason. Hover reads the gap record. |
| D79 "Refused — POLISH declined, reason recorded" (disposition) | `issue_disposition = DECLINED_BY_POLISH` |
| D86 "scientific precondition failure — method declined" | `method_outcome = NOT_RUN_PRECONDITION`, finding `block_type = SCIENTIFIC_PRECONDITION_FAILURE` |
| Brief §8 "refuse" as a keyboard verb (user action) | `REJECT_PROPOSAL` → disposition `RESOLVED`, with the rejection recorded as the choice |

## depth_direction

Direction of a depth grid. D3, D88. Not a sample or stage status.

| Value | Meaning | Rows | Preferred user-facing wording |
|---|---|---|---|
| `ASCENDING` | Depth increases down the file. | D3, D88 | Depth increases down the file |
| `DESCENDING` | Depth decreases down the file (bottom-up log). | D3, D88 | Depth decreases down the file (bottom-up log) |

## depth_regularity

Whether the grid is regular. D67. Not a sample or stage status. The value is the caller's classification. Comparing it to the samples would need a tolerance, and no tolerance is approved, so this module does not recompute it. A grid may carry None instead of either value. None means the regularity has not been classified yet. It is not a third enum value.

| Value | Meaning | Rows | Preferred user-facing wording |
|---|---|---|---|
| `REGULAR` | The caller classified the grid as regular. | D67 | Evenly spaced |
| `IRREGULAR` | The caller classified the grid as irregular. | D67 | Unevenly spaced |

## curve_role

Applies to a curve. Rows: D32, D40, F2.

| Value | Meaning | Rows | Preferred user-facing wording |
|---|---|---|---|
| `INDEX` | The depth index of the file. | D32 | Depth index |
| `MEASURED_LOG` | A measured log curve. | D32 | Measured log |
| `DRILLING` | A drilling measurement carried in the file. | D32 | Drilling measurement |
| `ANCILLARY` | Coordinates, facies labels, or QC flags: loaded and displayed, excluded from processing. | D40 | Supporting data: shown, not processed |
| `SYNTHETIC_SOURCE` | Vendor-computed (`*_SYNT`): never treated as a measurement, never a derivation input. | D40 | Vendor-computed: never treated as measured |
| `GEOMETRIC_REFERENCE` | Computed geometric reference that must track the index. The TVD role. Name decided by the owner 9 Oct 2026 (OD-17). | D32, F2, OD-17 | Geometric reference (TVD) |
| `UNKNOWN` | The role is not established. | D32 | Role not established |

## evidence_tier

Applies to curve identification. Rows: D33. Appendix A adds `NO_MATCH` to D33's four tiers.

| Value | Meaning | Rows | Preferred user-facing wording |
|---|---|---|---|
| `CITED` | The identification is cited from a published or shipped mnemonic source. | D33 | Identified from a published source |
| `OBSERVED` | The identification was observed from the file, not only cited. | D33 | Identified from the file |
| `USER_DEFINED` | The user mapped this curve. Eligible for processing, and always labelled as user-mapped. | D33, D34 | User-mapped — not identified by POLISH |
| `PROPOSED` | POLISH proposed the identification and it is not yet a user mapping. Not eligible for processing. | D33, D34 | Suggested by POLISH, not confirmed |
| `NO_MATCH` | No identification matched. Not eligible for processing. | D33, Appendix A | Not identified |

## processing_eligibility

Applies to a curve. Rows: D34, D11, F15.

| Value | Meaning | Rows | Preferred user-facing wording |
|---|---|---|---|
| `ELIGIBLE` | The curve may enter automatic processing. | D34 | Can be processed |
| `NOT_ELIGIBLE_NO_FAMILY` | No family is established, so automatic range validation does not run. | D34, D11, F15 | Not processed: no curve family |
| `NOT_ELIGIBLE_LOW_TIER` | The evidence tier is PROPOSED or NO_MATCH, so it does not unlock range validation or gap filling. | D34 | Not processed: identification not confirmed |
| `NOT_ELIGIBLE_UNIT_UNRESOLVED` | The unit is not resolved, so a range check would be a comparison without a unit. | D34, D11, F15, C1 | Not processed: unit not resolved |
| `NOT_ELIGIBLE_ROLE` | The role excludes the curve from processing (ancillary, synthetic source, or unknown). | D34, D40, C3 | Not processed: role excludes it |

## unit_interpretation

Applies to a curve. Rows: C1, D87.

| Value | Meaning | Rows | Preferred user-facing wording |
|---|---|---|---|
| `RECOGNISED` | The declared unit is a known unit for this curve. | C1, D87 | Unit recognised |
| `ABSENT` | The file declares no unit. | C1, D87 | No unit in the file |
| `EMPTY` | A unit field is present and empty. | C1, D87 | Unit field blank |
| `UNRECOGNISED` | A unit text is present and is not a known unit. | C1, D87 | Unit not recognised |
| `INCOMPATIBLE_WITH_FAMILY` | The unit is recognised and its dimension is not one of the family's accepted dimensions. | C1, D87, D90 | Unit does not fit this curve family |

## validation_outcome

Applies to a curve. Rows: UXC9. Wording is the UXC9 status language table.

| Value | Meaning | Rows | Preferred user-facing wording |
|---|---|---|---|
| `PASSED` | A rule was applied and no violation was found. | UXC9 | Validated against rule set vX.Y |
| `PLAUSIBILITY_WARNING` | A rule was applied and a warning-level violation was found. | UXC9 | Plausibility warning |
| `HARD_VIOLATION_EXCLUDED` | A rule was applied and a hard violation was found; the measured value is excluded from processing. | UXC9 | Measured value excluded from processing |
| `NOT_ELIGIBLE` | No eligible rule was applied, because family or unit confidence is insufficient. This is not a pass. | UXC9, D11, D87 | Not automatically validated |
| `PENDING` | Validation has not been run. | UXC9 | Validation pending |
| `NOT_APPLICABLE` | An eligible curve whose samples are all absent was not validated. It is not a pass. | UXC9, F06 | Validation method not applicable |
| `CHECKED_BY_DEPTH_AXIS` | The depth index. Depth Axis checked it: every depth is a number, depths increase, and the spacing and end depths are compared with the header. No range rule applies to it. | D108, UXC9 | Checked by Depth Axis |

## sample_status

Applies to a sample. Rows: D44. There is no `REFUSED` value.

| Value | Meaning | Rows | Preferred user-facing wording |
|---|---|---|---|
| `MEASURED` | The sample is the measured value. | D44 | Measured value |
| `INVALID` | The value is outside a confirmed hard limit. An impossible value is `EXCLUDED` at once. A suspicious sample's include-or-exclude decision is separate. | D44, D11, D92 | Outside a hard limit |
| `ABSENT` | No value is present at this sample, including samples in a gap POLISH declined to fill. | D44, Appendix A.2 | No value |
| `CREATED` | POLISH created this value, and a provenance record exists for it. | D44 | Created by POLISH |
| `CHANGED` | POLISH changed the stored value. Unit conversion is not this status (OD-05). | D44, OD-05 | Changed by POLISH |
| `RESAMPLED` | The sample belongs to a resampled child dataset. | D44 | Resampled |

## output_inclusion

Applies to an invalid sample, and to a measured sample outside a plausibility limit (D92). An impossible sample is EXCLUDED at once (domain expert, follow-up answer 2, written). A suspicious sample stays PENDING_DECISION until the user answers. Rows: D17, D44, D92 (dad, 1.2), D11. The original file is never opened for writing.

| Value | Meaning | Rows | Preferred user-facing wording |
|---|---|---|---|
| `PENDING_DECISION` | A suspicious sample has no recorded include-or-exclude decision yet. | D44, D92 | Keep or exclude: not decided |
| `EXCLUDED` | The sample is left out of the processed file and not used by later stages. Impossible samples are excluded automatically. It stays visible and marked. The original file is unchanged. | D17, D44, D92, D11 | Left out of the processed file |
| `KEPT` | A recorded decision keeps the sample in the processed file; a kept suspicious sample is used by later stages and stays flagged. | D44, D92 | Kept in the processed file |

## gap_class

Applies to a gap. Rows: D49, F6. The record also carries evidence and a confidence. No numeric confidence scale is approved, so both are text supplied with the classification.

| Value | Meaning | Rows | Preferred user-facing wording |
|---|---|---|---|
| `OUTSIDE_INTERVAL` | The gap lies outside the measured interval. | D49, F6 | Outside the logged interval |
| `TOOL_ABSENCE_EVIDENCED` | An interior gap is shared across curves from the same tool. That is evidence consistent with tool absence, not proof. | D49, F6 | Likely tool not run here (shared gap) |
| `DROPOUT` | An interior gap is shorter than the tool's vertical resolution. | D49, F6 | Short dropout |
| `AMBIGUOUS` | The gap is none of the classes above. Only this class needs a threshold, and the evidence and confidence are part of the record. | D49, F6 | Unexplained gap |

## gap_fill_outcome

Applies to a gap. Rows: D50, D52, D56.

| Value | Meaning | Rows | Preferred user-facing wording |
|---|---|---|---|
| `NOT_REQUESTED` | Filling was not requested. | D50 | Not filled: not requested |
| `FILLED` | The gap was filled. | D50 | Filled by POLISH |
| `REFUSED` | POLISH declined to fill. A non-empty reason is required. Samples stay `ABSENT`. | D52, D56, Appendix A.2 | Not filled: POLISH declined (reason shown) |
| `NOT_FILLABLE` | The class is structurally not fillable. Tool absence is never fillable, and that is not an overridable flag. | D50 | Cannot be filled |

## method_outcome

Applies to one method attempt in Stages 5–8. Rows: D86, UXC7.

| Value | Meaning | Rows | Preferred user-facing wording |
|---|---|---|---|
| `RUN` | The method ran. | D86 | Run |
| `NOT_RUN_PRECONDITION` | The method did not run because a scientific precondition failed. | D86, UXC7 | This method was not run |
| `NOT_RUN_NOT_REQUESTED` | The method did not run because it was not requested. | D86 | Not requested |

"This method was not run" is the UXC2 wording for a scientific precondition failure. It is the display sentence for `NOT_RUN_PRECONDITION`, not for `NOT_RUN_NOT_REQUESTED`.

## block_type

Applies to a finding. Rows: D86, UXC2. Wording is the UXC2 language table. The Avoid column is part of that table.

| Value | Meaning | Rows | Preferred user-facing wording |
|---|---|---|---|
| `INFORMATIONAL` | A discrepancy that is recorded. It blocks export only until it is dispositioned. | D86, D79 | Notice: acknowledge or defer it before export. Avoid "Warning" if nothing is wrong. |
| `AMBIGUOUS_INTERPRETATION` | An ambiguity that needs a recorded choice. It blocks export until it is dispositioned. A deferral is listed in the export. | D86, D79 | Your decision is required. Avoid "Error". |
| `RULE_DEPENDENT_WARNING` | Processing stays ineligible until the user maps the curve explicitly, acknowledges that, or defers. | D86 | Map explicitly to continue this analysis. Avoid "Auto-fix". |
| `SCIENTIFIC_PRECONDITION_FAILURE` | The method was declined. Disposition is `DECLINED_BY_POLISH`, set automatically. Export is not blocked. | D86, UXC7 | This method was not run. Avoid "Failed" or "try again". |
| `STRUCTURAL_DATA_FAILURE` | The file or the workflow cannot continue. No disposition clears it. Export stays blocked. | D86 | This file cannot proceed past Depth Axis. Avoid "Accept anyway". |
| `EXPORT_CONFORMANCE_FAILURE` | The export itself does not conform. It is fixed upstream or it is not exported. | D86 | Export is blocked until this is corrected. Avoid "Force export". |

UXC2's structural sentence names Depth Axis because that is the worked example of a structural stop. The export effect for every structural finding is the same: export is blocked and the workflow stops at that stage.

## issue_disposition

Applies to a finding. Rows: D79, D86.

| Value | Meaning | Rows | Preferred user-facing wording |
|---|---|---|---|
| `UNDISPOSITIONED` | Non-terminal. The finding has no disposition yet. Silence is not a completed state. | D79 | Open |
| `RESOLVED` | Terminal. The user chose an option, rejected a proposal, or mapped explicitly. | D79, Appendix A.3 | Resolved |
| `ACCEPTED` | Terminal. The user acknowledged an informational finding, or acknowledged a rule-dependent warning and left processing ineligible. | D79, Appendix A.3 | Acknowledged |
| `DEFERRED` | Terminal. Does not block export. A non-empty reason is required, and the deferral is listed in the export. | D79, Appendix A.3 | Deferred |
| `DECLINED_BY_POLISH` | Terminal. POLISH declined. Replaces D79's bare "Refused". Set automatically on a scientific precondition failure. | D79, D86 | Not done by POLISH |

## dependency_state

Applies to a result or a decision. Rows: D80. STALE carries a cause.

| Value | Meaning | Rows | Preferred user-facing wording |
|---|---|---|---|
| `CURRENT` | The result or decision still matches its inputs. | D80 | Up to date |
| `STALE` | An upstream change has marked this result or decision non-current. The cause is recorded. Export is blocked when this dependency affects export. | D80 | Out of date: an earlier input changed |

Which nodes affect exported claims is not decided in this schema.

## stage_status

Applies to a stage. Rows: D80, D86.

| Value | Meaning | Rows | Preferred user-facing wording |
|---|---|---|---|
| `NOT_RUN` | The stage has not been run. | D80, D86 | Not run yet |
| `RUNNING` | The stage is running. | D80, D86 | Running |
| `COMPLETE` | The stage has completed. | D80, D86 | Done |
| `STALE` | An upstream change has marked the stage non-current. | D80, D86 | Out of date: an earlier input changed |
| `BLOCKED` | The stage is blocked. | D80, D86 | Blocked |
| `REFUSED_STRUCTURAL` | The stage stopped on a structural data failure. | D80, D86 | This file cannot proceed past Depth Axis |

## user_action

Actions a person may take. Rows: D79, D86, UXC2. Which of these a block type permits is the matrix below.

| Value | Meaning | Rows | Preferred user-facing wording |
|---|---|---|---|
| `ACKNOWLEDGE` | Accept an informational finding, or accept a rule-dependent warning while processing stays ineligible. | D86, Appendix A.3 | Acknowledge |
| `DEFER` | Defer the finding with a reason. Terminal, and listed in the export. | D79, Appendix A.3 | Defer (reason required) |
| `CHOOSE_OPTION` | Choose among interpretations. A rationale is recorded. Yields `RESOLVED`. | D86, Appendix A.3 | Choose (reason required) |
| `REJECT_PROPOSAL` | Reject POLISH's proposal. The rejection is the recorded choice. Yields `RESOLVED`. | Appendix A.2, D79 | Reject POLISH's proposal (reason required) |
| `MAP_EXPLICITLY` | Map the curve explicitly: choose the family it behaves as (required) and, optionally, your own name for it. Yields `RESOLVED`. | D86, D91, Appendix A.3 | Map explicitly (reason required) |

## Block type, actions, disposition, export

Appendix A.3. Deferral, decided 15 Sept: `DEFERRED` is terminal and does not block export. Every deferral and its reason is listed prominently in the export.

There is no action, parameter, or flag that overrides a structural or conformance block.

| Block type | User actions | Resulting disposition | Export effect | Preferred UI language (UXC2) |
|---|---|---|---|---|
| `INFORMATIONAL` | `ACKNOWLEDGE` · `DEFER` (reason) | `ACCEPTED` · `DEFERRED` | Blocks only until dispositioned | Notice: acknowledge or defer it before export |
| `AMBIGUOUS_INTERPRETATION` | `CHOOSE_OPTION` (rationale) · `REJECT_PROPOSAL` (rationale) · `DEFER` (reason) | `RESOLVED` · `RESOLVED` · `DEFERRED` | Blocks until dispositioned; deferrals listed in the export | Your decision is required |
| `RULE_DEPENDENT_WARNING` | `MAP_EXPLICITLY` (label) · `ACKNOWLEDGE` (processing stays ineligible) · `DEFER` (reason) | `RESOLVED` · `ACCEPTED` · `DEFERRED` | Blocks until dispositioned | Map explicitly to continue this analysis |
| `SCIENTIFIC_PRECONDITION_FAILURE` | view only | `DECLINED_BY_POLISH`, set automatically | Does not block export; recorded in refusals | This method was not run |
| `STRUCTURAL_DATA_FAILURE` | view only | none — stays open | Blocks export; workflow stops at that stage | This file cannot proceed past Depth Axis |
| `EXPORT_CONFORMANCE_FAILURE` | fix upstream only | none | Blocks until the condition no longer holds | Export is blocked until this is corrected |
