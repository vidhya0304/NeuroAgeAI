def calculate_brain_age_gap(predicted_brain_age, chronological_age):
    """
    Calculate Brain Age Gap (BAG).

    BAG = Predicted Brain Age - Chronological Age
    """
    return predicted_brain_age - chronological_age


def assess_brain_health(brain_age_gap):
    """
    Assess brain health based on Brain Age Gap.
    """

    if brain_age_gap <= -5:
        status = "Excellent Brain Health"
        score = 100
        recommendation = (
            "Brain appears younger than chronological age. "
            "Continue your healthy lifestyle."
        )

    elif brain_age_gap <= 2:
        status = "Healthy Brain Aging"
        score = 90
        recommendation = (
            "Brain aging is consistent with chronological age. "
            "Maintain healthy habits."
        )

    elif brain_age_gap <= 5:
        status = "Mild Accelerated Brain Aging"
        score = 75
        recommendation = (
            "Maintain a healthy lifestyle and schedule periodic follow-up."
        )

    else:
        status = "High Risk of Accelerated Brain Aging"
        score = 50
        recommendation = (
            "Further clinical assessment is recommended."
        )

    return status, score, recommendation


def generate_brain_health_assessment(
    predicted_brain_age,
    chronological_age
):
    """
    Generate complete brain health assessment.
    """

    brain_age_gap = calculate_brain_age_gap(
        predicted_brain_age,
        chronological_age
    )

    status, score, recommendation = assess_brain_health(
        brain_age_gap
    )

    return {
        "chronological_age": chronological_age,
        "predicted_brain_age": predicted_brain_age,
        "brain_age_gap": brain_age_gap,
        "brain_health_status": status,
        "brain_health_score": score,
        "recommendation": recommendation
    }