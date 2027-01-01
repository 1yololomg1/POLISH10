Read: 3 curves, 0 open questions, 0 refusals
This report shows POLISH's reading with the decisions in the session applied.

## File identity
- Name: maple-4.las
- SHA-256: 58bcfd129324cb33c484feaa29df16bb747aaf616ea5f4cb16cec51243a017c9
- Size: 276 bytes

## Stage 0
- Status: COMPLETE
- Encoding: utf-8 (strict UTF-8 decode of the whole file; no byte-order mark)
- VERS: 2.0
- WRAP: NO
- NULL: -999.25
- STRT: 100.0 M
- STOP: 102.0 M
- STEP: 0.5 M

## Depth axis
- Status: COMPLETE
- Direction: ASCENDING
- Regularity: REGULAR
- Depth unit: M
- Declared step: 0.5 M
- Observed step: 0.5 M
- Corrected step: not recorded
- Recorded STRT: 100.0 M
- Recorded STOP: 102.0 M
- Displacement: not recorded
- Primary standard step: 0.1524 M
- Alias: DEPT from DEPT (column 0)

## Curves
### Column 0 — DEPT
- Unit as written: M
- Description:  DEPTH
- Family: DEPTH
- Qualifiers: none recorded
- Role: The depth index of the file.
- Tier: The identification is cited from a published or shipped mnemonic source.
- Eligibility: The curve may enter automatic processing.
- Match trace:
  - shipped_mnemonics / DEPT / exact / applied
  - stage_1 / DEPT / index / applied

### Column 1 — GR
- Unit as written: GAPI
- Description:  GAMMA
- Family: GAMMA_RAY_TOTAL
- Qualifiers: none recorded
- Role: A measured log curve.
- Tier: The identification is cited from a published or shipped mnemonic source.
- Eligibility: The curve may enter automatic processing.
- Match trace:
  - shipped_mnemonics / GR / exact / applied

### Column 2 — DT
- Unit as written: US/FT
- Description:  SONIC
- Family: SONIC_COMPRESSIONAL
- Qualifiers: none recorded
- Role: A measured log curve.
- Tier: The identification is cited from a published or shipped mnemonic source.
- Eligibility: The curve may enter automatic processing.
- Match trace:
  - shipped_mnemonics / DT / exact / applied

## Units
### DEPT
- Outcome: The declared unit is a known unit for this curve.
- Canonical unit: M
- Dimension: length
- Eligibility: The curve may enter automatic processing.

### GR
- Outcome: The declared unit is a known unit for this curve.
- Canonical unit: GAPI
- Dimension: gamma_api
- Eligibility: The curve may enter automatic processing.

### DT
- Outcome: The declared unit is a known unit for this curve.
- Canonical unit: US/FT
- Dimension: acoustic_slowness
- Eligibility: The curve may enter automatic processing.

## Validity
### DEPT
- Not automatically validated
- Reason: no family rule
- Evidence: A versioned family rule for this family and unit in the rule library.

### GR
- Validated against rule set v1
- Family rules applied: GAMMA_RAY_TOTAL

### DT
- Validated against rule set v1
- Family rules applied: SONIC_COMPRESSIONAL

## Gap inventory
### GR column 1, samples 2–3
- Class: The gap is none of the classes above. Only this class needs a threshold, and the evidence and confidence are part of the record.
- Evidence: no co-tool evidence available Vertical resolution is OD-13 and unset, so DROPOUT cannot apply. The ambiguous threshold is OD-13 and unset, so this interior gap is AMBIGUOUS.
- Confidence: not assessed
- Fill: Filling was not requested.

## Default passes
No pass choice applies to this file.

## Prefix strips
No prefix strip applies to this file.

## Findings
### Notices
- VERS value '2.0' is not major version 3 (major version 2). The file was parsed as LAS 2.0.
  the whole file
  Acknowledged. This well. Recorded 2026-12-20T20:21:30.567984+00:00 (dec-9a5d5daf52194263877f28b4bddf87f4)
- Pass 2 description text differs from the file text by surrounding whitespace only, on column(s) 0, 1, 2. No sample value was changed.
  the whole file
  Acknowledged. This well. Recorded 2026-12-20T20:21:30.570692+00:00 (dec-86e5eda51bd34774ade321c080fb6a13)
- Curve DEPT was not automatically validated: no family rule. Evidence that would make it eligible: A versioned family rule for this family and unit in the rule library.
  DEPT (column 0)
  Acknowledged. This well. Recorded 2026-12-20T20:21:30.573691+00:00 (dec-7692fae8831a4013ba80cd464719faae)

## Refusals and non-eligibility
No refusals

### Non-eligibility
- Column 0 DEPT, validity: Not automatically validated
  Reason: no family rule

## Deferred
No deferred items.

## Session
- Name: maple-4.polish-session.json
- SHA-256: bdad5f83c8b697df6086b4c92f5fb78cf6453e4f3b948661cc0935cc129d196d

## Export
Export permitted.

## Versions
- App: 0.0.0
- families: 2
- mnemonics: 1
- qualifier_tokens: 1
- unit_spellings: 1
- validity_rules: 1
- vendor_prefixes: 1

## Not verified
- null_comparison.json (PARTIAL): D66. Not verified against the CWLS LAS specification (OD-24).
- null_sentinels.json (PARTIAL): D66, F19. Not verified against the CWLS LAS specification (OD-24). Scientific notation is not a candidate and is not nonconforming.

## Local tables
- Name: tables
- Found: yes
- Read: yes

## Not available from the engine
None.

## Stages
- Stage 0 Ingest: COMPLETE
- Stage 1 Depth axis: COMPLETE
- Stage 2 Identify: COMPLETE
- Stage 3 Interpret units: COMPLETE
- Stage 4 Assess validity: COMPLETE

