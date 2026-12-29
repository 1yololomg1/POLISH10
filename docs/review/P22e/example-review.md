Read: 5 curves, 0 open questions, 2 not done by POLISH
This report shows POLISH's reading with the decisions in the session applied.

## File identity
- Name: well.las
- SHA-256: 85d556b7058b76199b594f17b3b8d8c3ce790edab56c9f15c1c3d7fb4bc35c31
- Size: 1507 bytes

## Ingest
- Status: Done
- Encoding: utf-8 (strict UTF-8 decode of the whole file; no byte-order mark)
- VERS: 2.0
- WRAP: NO
- NULL: -999.25
- STRT: 1000.0 M
- STOP: 1019.5 M
- STEP: 0.5 M

## Depth Axis
- Status: Done
- Direction: Depth increases down the file
- Regularity: Evenly spaced
- Depth unit: M
- Declared step: 0.5 M
- Observed step: 0.5 M
- Corrected step: not recorded
- Recorded STRT: 1000.0 M
- Recorded STOP: 1019.5 M
- Displacement: not recorded
- Primary standard step: 0.1524 M
- Alias: DEPT from DEPT (column 0)

## Curves
### Column 0 — DEPT
- Unit as written: M
- Description:  DEPTH
- Family: Depth measurement (DEPTH)
- Role: Depth index
- Tier: Identified from a published source
- Eligibility: Can be processed
- Match trace:
  - Shipped mnemonic table, DEPT, mnemonic as written, applied
  - Stage 1 depth, DEPT, depth reference, applied

### Column 1 — GR
- Unit as written: GAPI
- Description:  GAMMA
- Family: Total gamma ray (GAMMA_RAY_TOTAL)
- Role: Measured log
- Tier: Identified from a published source
- Eligibility: Can be processed
- Match trace:
  - Shipped mnemonic table, GR, mnemonic as written, applied

### Column 2 — RM
- Unit as written: OHMM
- Description:  MUD
- Family: not recorded
- Role: Role not established
- Tier: Not identified
- Eligibility: Not processed: identification not confirmed
- Match trace:
  - Names kept as written, RM, not offered for mapping, not applied

### Column 3 — APPLE
- Unit as written: API
- Description:  APPLE
- Family: not recorded
- Role: Role not established
- Tier: Not identified
- Eligibility: Not processed: identification not confirmed
- Match trace:
  - Shipped mnemonic table, APPLE, no table entry, not applied

### Column 4 — DTS
- Unit as written: US/FT
- Description:  SHEAR
- Family: Shear transit time (SONIC_SHEAR)
- Role: Measured log
- Tier: Identified from a published source
- Eligibility: Can be processed
- Match trace:
  - Shipped mnemonic table, DTS, mnemonic as written, applied

## Units
### DEPT
- Outcome: Unit recognised
- Canonical unit: M
- Eligibility: Can be processed

### GR
- Outcome: Unit recognised
- Canonical unit: GAPI
- Eligibility: Can be processed

### RM
- Outcome: Unit recognised
- Canonical unit: OHMM
- Eligibility: Not processed: identification not confirmed

### APPLE
- Outcome: Unit recognised
- Canonical unit: GAPI
- Eligibility: Not processed: identification not confirmed

### DTS
- Outcome: Unit recognised
- Canonical unit: US/FT
- Eligibility: Can be processed

## Validity
### DEPT
- Checked by Depth Axis

### GR
- Validated against rule set v1
- Family rules applied: GAMMA_RAY_TOTAL

### RM
- Not automatically validated
- Reason: low tier
- Evidence: An evidence tier of CITED, OBSERVED, or USER_DEFINED.

### APPLE
- Not automatically validated
- Reason: low tier
- Evidence: An evidence tier of CITED, OBSERVED, or USER_DEFINED.

### DTS
- Not automatically validated
- Reason: no family rule
- Evidence: A versioned family rule for this family and unit in the rule library.

## Gap inventory
### GR, 1010.00 to 1012.00 M, 5 samples
- Class: Unexplained gap
- Reason: POLISH has no agreed limit yet for a short dropout or for a tool that was not run, so it does not guess which this is.
- Confidence: not assessed
- Fill: Not filled: not requested

## Default passes
No pass choice applies to this file.

## Prefix strips
No prefix strip applies to this file.

## Findings
### Notices
- VERS value '2.0' is not major version 3 (major version 2). The file was parsed as LAS 2.0.
  the whole file
  Acknowledged. This well. Recorded 2026-12-28 23:48 UTC (dec-6dd03670a00f4ed2bc53a6066c8e12df)
- Pass 2 description text differs from the file text by surrounding whitespace only, on column(s) 0, 1, 2, 3, 4. No sample value was changed.
  the whole file
  Acknowledged. This well. Recorded 2026-12-28 23:48 UTC (dec-4d2338f44a1a4f5795ad5238aa7974d8)
- Mnemonic RM is not recognised. It is preserved exactly and is not processed.
  RM (column 2)
  Acknowledged. This well. Recorded 2026-12-28 23:48 UTC (dec-353d6b78f4594e8eaa054969bcaecc9a)
- Curve RM was not automatically validated: low tier. Evidence that would make it eligible: An evidence tier of CITED, OBSERVED, or USER_DEFINED.
  RM (column 2)
  Acknowledged. This well. Recorded 2026-12-28 23:48 UTC (dec-8d91865941c74aba9035bcb76c1f95bc)
- Curve APPLE was not automatically validated: low tier. Evidence that would make it eligible: An evidence tier of CITED, OBSERVED, or USER_DEFINED.
  APPLE (column 3)
  Acknowledged. This well. Recorded 2026-12-28 23:48 UTC (dec-ee47d0bc2361436692f3fb92dbe3d4f1)
- Curve DTS was not automatically validated: no family rule. Evidence that would make it eligible: A versioned family rule for this family and unit in the rule library.
  DTS (column 4)
  Acknowledged. This well. Recorded 2026-12-28 23:48 UTC (dec-2cbdb13bf8e24815a5dc6c6cc194ea87)

### Questions
- Curve APPLE unit 'API' has more than one meaning (gamma_api (GAPI), api_gravity (API)). The family does not accept exactly one of them, so the unit stays unrecognised.
  APPLE (column 3)
  Option chosen. This well. Recorded 2026-12-28 23:48 UTC. option GAPI. this well uses that option (dec-5725eadc717f4205ac9ed7b2950ae52a)

### Rule warnings
- Mnemonic APPLE is not recognised. It is preserved exactly and is not processed until you choose which family it behaves as.
  APPLE (column 3)
  Acknowledged. This well. Recorded 2026-12-28 23:48 UTC (dec-5993694f5ff34837b2c0132f38f7d7e6)

## Not done by POLISH
- RM, APPLE: low tier: An evidence tier of CITED, OBSERVED, or USER_DEFINED.
- DTS: no family rule: A versioned family rule for this family and unit in the rule library.

## Deferred
No deferred items.

## Session
- Name: well.polish-session.json
- SHA-256: 602f9f2b604e3136c3c997c7e15e4ab08a97cdc047cdfb826a646e90ef1c1dbb

## Export
Export permitted.

## QC images
No QC image was written.

## Versions
- POLISH: 0.1.0
- families: 2
- mnemonics: 1
- qualifier tokens: 1
- unit spellings: 1
- validity rules: 1
- vendor prefixes: 1

## Not verified
- How POLISH compares values with the file's NULL has not been checked against the CWLS LAS specification.
- The list of common NULL values POLISH warns about has not been checked against the CWLS LAS specification.

## Local tables
- Name: tables
- Found: yes
- Read: yes

## Not available from the engine
None.

## Stages
- Ingest: Done
- Depth Axis: Done
- Identification: Done
- Units: Done
- Validity: Done

