# MIMIC-III Table Relationships

This document explains how the MIMIC-III tables in `data/` relate to each other and which keys to use when joining.

## Core Entity Hierarchy

Use this hierarchy as the default mental model:

1. `PATIENTS` (one row per person, keyed by `SUBJECT_ID`)
2. `ADMISSIONS` (one row per hospital stay, keyed by `HADM_ID`, belongs to a patient via `SUBJECT_ID`)
3. `ICUSTAYS` (one row per ICU stay, keyed by `ICUSTAY_ID`, belongs to an admission via `HADM_ID` and patient via `SUBJECT_ID`)
4. Event/fact tables (many rows per ICU stay/admission/patient)
5. Dictionary tables (`D_*`) that decode coded fields (`ITEMID`, `ICD9_CODE`, CPT ranges)

## Key Join Columns

- `SUBJECT_ID`: patient-level key
- `HADM_ID`: hospital-admission-level key
- `ICUSTAY_ID`: ICU-stay-level key
- `ITEMID`: concept key for ICU events (`D_ITEMS`) or labs (`D_LABITEMS`)
- `CGID`: caregiver key (`CAREGIVERS`)
- `ICD9_CODE`: diagnosis/procedure code key (`D_ICD_*`)
- `CPT_CD`: procedural billing code (`CPTEVENTS`), mapped to `D_CPT` via code ranges

## High-Level Relationship Graph

```text
PATIENTS (SUBJECT_ID)
  -> ADMISSIONS (SUBJECT_ID, HADM_ID)
      -> ICUSTAYS (SUBJECT_ID, HADM_ID, ICUSTAY_ID)
          -> ICU event tables (CHARTEVENTS, INPUTEVENTS_*, OUTPUTEVENTS, DATETIMEEVENTS, PROCEDUREEVENTS_MV)

Dictionary tables:
- D_ITEMS      <- ITEMID from ICU event tables (+ MICROBIOLOGYEVENTS SPEC/ORG/AB item ids)
- D_LABITEMS   <- ITEMID from LABEVENTS
- D_ICD_DIAGNOSES <- ICD9_CODE from DIAGNOSES_ICD
- D_ICD_PROCEDURES <- ICD9_CODE from PROCEDURES_ICD
- D_CPT        <- CPT_CD ranges from CPTEVENTS
- CAREGIVERS   <- CGID from charting/order/note tables
```

## Table-by-Table Relationships

### Core Tables

- `PATIENTS.csv`
  - Primary key: `SUBJECT_ID`
  - Parent of: `ADMISSIONS`, `ICUSTAYS`, and most fact tables via `SUBJECT_ID`

- `ADMISSIONS.csv`
  - Primary key: `HADM_ID`
  - Foreign key: `SUBJECT_ID -> PATIENTS.SUBJECT_ID`
  - Parent of: admission-level and ICU-level tables that carry `HADM_ID`

- `ICUSTAYS.csv`
  - Primary key: `ICUSTAY_ID`
  - Foreign keys: `SUBJECT_ID -> PATIENTS`, `HADM_ID -> ADMISSIONS`
  - Parent of: ICU event tables with `ICUSTAY_ID`
  - Derived from transfer records (conceptually from `TRANSFERS`)

- `TRANSFERS.csv`
  - Links to: `PATIENTS` (`SUBJECT_ID`), `ADMISSIONS` (`HADM_ID`), `ICUSTAYS` (`ICUSTAY_ID`)
  - Describes ward/careunit movement during hospitalization

- `CALLOUT.csv`
  - Links to: `PATIENTS` (`SUBJECT_ID`), `ADMISSIONS` (`HADM_ID`)
  - ICU discharge planning workflow, not a strict ICU-event stream

- `SERVICES.csv`
  - Links to: `PATIENTS` (`SUBJECT_ID`), `ADMISSIONS` (`HADM_ID`)
  - Service-level assignment changes during admission

- `DRGCODES.csv`
  - Links to: `PATIENTS` (`SUBJECT_ID`), `ADMISSIONS` (`HADM_ID`)
  - Billing DRG groupings at admission level

### ICU Event Tables (mostly `ITEMID -> D_ITEMS`)

- `CHARTEVENTS.csv`
  - Links to: `PATIENTS` (`SUBJECT_ID`), `ADMISSIONS` (`HADM_ID`), `ICUSTAYS` (`ICUSTAY_ID`)
  - Dictionary joins: `ITEMID -> D_ITEMS.ITEMID`, `CGID -> CAREGIVERS.CGID`

- `DATETIMEEVENTS.csv`
  - Links to: `PATIENTS`, `ADMISSIONS`, `ICUSTAYS`
  - Dictionary joins: `ITEMID -> D_ITEMS`, `CGID -> CAREGIVERS`

- `INPUTEVENTS_CV.csv`
  - Links to: `PATIENTS`, `ADMISSIONS`, `ICUSTAYS`
  - Dictionary joins: `ITEMID -> D_ITEMS`, `CGID -> CAREGIVERS`
  - CareVue-era input events

- `INPUTEVENTS_MV.csv`
  - Links to: `PATIENTS`, `ADMISSIONS`, `ICUSTAYS`
  - Dictionary joins: `ITEMID -> D_ITEMS`, `CGID -> CAREGIVERS`
  - MetaVision-era input events

- `OUTPUTEVENTS.csv`
  - Links to: `PATIENTS`, `ADMISSIONS`, `ICUSTAYS`
  - Dictionary joins: `ITEMID -> D_ITEMS`, `CGID -> CAREGIVERS`

- `PROCEDUREEVENTS_MV.csv`
  - Links to: `PATIENTS`, `ADMISSIONS`, `ICUSTAYS`
  - Dictionary join: `ITEMID -> D_ITEMS`
  - MetaVision procedural event log (distinct from ICD procedure coding)

### Lab, Microbiology, and Notes

- `LABEVENTS.csv`
  - Links to: `PATIENTS` (`SUBJECT_ID`), `ADMISSIONS` (`HADM_ID`)
  - Dictionary join: `ITEMID -> D_LABITEMS.ITEMID`
  - Important: outpatient labs may have null `HADM_ID`

- `MICROBIOLOGYEVENTS.csv`
  - Links to: `PATIENTS` (`SUBJECT_ID`), `ADMISSIONS` (`HADM_ID`)
  - Dictionary joins: `SPEC_ITEMID -> D_ITEMS.ITEMID`, `ORG_ITEMID -> D_ITEMS.ITEMID`, `AB_ITEMID -> D_ITEMS.ITEMID`

- `NOTEEVENTS.csv`
  - Links to: `PATIENTS` (`SUBJECT_ID`), `ADMISSIONS` (`HADM_ID`), `CAREGIVERS` (`CGID`)
  - Important: some note categories can have null `HADM_ID` (outpatient/non-ICU contexts)

### Diagnoses and Procedures (ICD)

- `DIAGNOSES_ICD.csv`
  - Links to: `PATIENTS` (`SUBJECT_ID`), `ADMISSIONS` (`HADM_ID`)
  - Dictionary join: `ICD9_CODE -> D_ICD_DIAGNOSES.ICD9_CODE`

- `PROCEDURES_ICD.csv`
  - Links to: `PATIENTS` (`SUBJECT_ID`), `ADMISSIONS` (`HADM_ID`)
  - Dictionary join: `ICD9_CODE -> D_ICD_PROCEDURES.ICD9_CODE`

### Medications and Billing Procedure Codes

- `PRESCRIPTIONS.csv`
  - Links to: `PATIENTS` (`SUBJECT_ID`), `ADMISSIONS` (`HADM_ID`), `ICUSTAYS` (`ICUSTAY_ID`)
  - Medication orders from provider order entry system

- `CPTEVENTS.csv`
  - Links to: `PATIENTS` (`SUBJECT_ID`), `ADMISSIONS` (`HADM_ID`)
  - CPT mapping to dictionary is range-based, not exact key:
    - join `CPTEVENTS.CPT_NUMBER` between `D_CPT.MINCODEINSUBSECTION` and `D_CPT.MAXCODEINSUBSECTION`
  - Also often analyzed with `SECTIONHEADER`/`SUBSECTIONHEADER` already present in CPTEVENTS

### Dictionary / Definition Tables

- `D_ITEMS.csv`
  - Defines ICU-side `ITEMID` concepts
  - Used by: `CHARTEVENTS`, `DATETIMEEVENTS`, `INPUTEVENTS_CV`, `INPUTEVENTS_MV`, `OUTPUTEVENTS`, `PROCEDUREEVENTS_MV`, and micro tables via `SPEC_ITEMID`/`ORG_ITEMID`/`AB_ITEMID`
  - Note: one clinical concept can have multiple ITEMIDs (CareVue vs MetaVision)

- `D_LABITEMS.csv`
  - Defines lab `ITEMID` concepts
  - Used by: `LABEVENTS`

- `D_ICD_DIAGNOSES.csv`
  - Defines diagnosis `ICD9_CODE`
  - Used by: `DIAGNOSES_ICD`

- `D_ICD_PROCEDURES.csv`
  - Defines procedure `ICD9_CODE`
  - Used by: `PROCEDURES_ICD`

- `D_CPT.csv`
  - Defines high-level CPT code ranges
  - Used by: `CPTEVENTS` via range join on numeric CPT code

- `CAREGIVERS.csv`
  - Defines caregiver roles by `CGID`
  - Used by: `CHARTEVENTS`, `DATETIMEEVENTS`, `INPUTEVENTS_CV`, `INPUTEVENTS_MV`, `OUTPUTEVENTS`, `NOTEEVENTS`

## Practical Join Patterns

- Patient cohort then ICU data:
  - `PATIENTS -> ADMISSIONS -> ICUSTAYS -> (CHARTEVENTS/INPUTEVENTS_*/OUTPUTEVENTS/etc.)`

- Diagnoses for an ICU cohort:
  - `ICUSTAYS -> ADMISSIONS -> DIAGNOSES_ICD -> D_ICD_DIAGNOSES`

- Labs for an admission:
  - `ADMISSIONS -> LABEVENTS -> D_LABITEMS`

- ICU charted concept extraction:
  - `CHARTEVENTS -> D_ITEMS` (and optionally `-> CAREGIVERS`)

## Files Present But Not Relational Tables

- `_mimic-iii-clinical-database-1.4.zip`
  - Archive artifact, not part of SQL-style table relationships.

## Source Notes

Relationship details above are aligned with official MIMIC-III table documentation (MIT-LCP MIMIC website docs, table-specific "Links to" sections).