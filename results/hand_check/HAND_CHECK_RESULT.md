# Hand check of the scripted corruptions

Two annotators independently checked 60 corrupted texts (2 per corruption type C1-C6 per dataset, 5 datasets), each shown beside its faithful text and the evidence.

- edit_is_exactly_as_intended (y/n): annotator 1 yes 60/60, annotator 2 yes 60/60, raw agreement 100%. Cohen's kappa undefined (no 'no' judgements).
- text_still_fluent (y/n): annotator 1 yes 60/60, annotator 2 yes 60/60, raw agreement 100%. Cohen's kappa undefined (no 'no' judgements).

Annotator notes led to six wording fixes (C5 'three listed' -> 'two listed'; C5 brief 'remaining adjustment'; C2 half-up rounding of the displayed value; C4 domain-specific fabricated-factor bank; C4 title masking; singular genre/tag grammar). None changes which claims are wrong, so oracle Statement-F1 is unchanged.
## Recheck (after fixes)

One annotator rechecked the 24 changed texts (recheck_reviewed.csv): 24/24 edit as intended, 24/24 fluent, 24/24 original note resolved.
The recheck raised one further note: C4 detailed texts still said "the three listed adjustments" after four listed factors. Fixed: C4 now says "four", keeping the fabricated text self-consistent (the same count cue removed from C5). This changed only the 300 C4 detailed texts per dataset; it is the same one-phrase substitution already verified for C5, and the pipeline tests confirm no claim changed.
