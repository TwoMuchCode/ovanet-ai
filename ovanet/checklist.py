"""Non-diagnostic history summary. See docs/PHASE_3.md for guidance and limits."""
from ovanet.contracts import ClinicalInput


def adult_context(age, years, reproductive_age):
    return (age is not None and 20 <= age <= 120 and years is not None
            and 8 < years < age and reproductive_age is True)


def evaluate_checklist(clinical: ClinicalInput) -> dict:
    age, years = clinical.age, clinical.years_since_menarche
    adult = adult_context(age, years, clinical.reproductive_age)
    notes = []
    if age is None or years is None:
        notes.append("Age or time since the first period is unknown. Timing needs professional review.")
    elif not (0 < age <= 120 and 0 <= years < age):
        notes.append("Check age and years since the first period. These entries are inconsistent.")
    elif years < 1:
        notes.append("Cycle variability is common in the first year after the first period.")
    elif age < 20 or years <= 8:
        notes.append("Early reproductive years require age-specific assessment. In adolescents, clinicians "
                     "review both persistent cycle irregularity and androgen excess and exclude other causes.")
    elif clinical.reproductive_age is not True:
        notes.append("Adult reproductive-stage eligibility has not been confirmed.")

    fields = {"Reported irregular cycles": clinical.cycle_irregular,
              "Clinician-assessed androgen excess": clinical.hyperandrogenism}
    if adult:
        fields["Polycystic ovarian morphology on a professional ultrasound report"] = clinical.professional_pcom
        if clinical.cycle_irregular and clinical.hyperandrogenism:
            notes.append("With both findings, an ultrasound may be unnecessary for PCOS assessment.")
    else:
        notes.append("Adult ultrasound findings are excluded from this review.")
    if clinical.amh is not None or clinical.lh_fsh is not None:
        notes.append("Hormone values require professional interpretation. No fixed laboratory cutoffs are used.")
    yes = [key for key, value in fields.items() if value is True]
    missing = [key for key, value in fields.items() if value is None]
    summary = ("Discuss the reported findings with a qualified clinician." if yes else
               "Information is incomplete." if missing else
               "No positive answers were entered. This cannot rule out a condition.")
    return dict(criteria_met=yes, criteria_unknown=missing,
                reported_absent=[key for key, value in fields.items() if value is False],
                n_met=len(yes), summary=summary, adolescent_caution=None if adult else notes[0],
                notes=notes, adult_context=adult,
                disclaimer="This history summary does not diagnose PCOS. A clinician must assess symptoms "
                           "and other possible causes. The image score is independent.")
