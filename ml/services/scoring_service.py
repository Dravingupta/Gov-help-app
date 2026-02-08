class ScoringService:
    def __init__(self):
        # Weights from requirements
        self.weights = {
            "location": 0.35,
            "visual_change": 0.30,
            "repair": 0.25,
            "metadata": 0.10
        }

    def calculate_final_score(self, location_score, visual_change_score, repair_prob, metadata_score):
        """
        Calculate weighted final score.
        All inputs should be 0-100 or 0-1. 
        Adjusting repair_prob to 0-100 scale if needed.
        """
        # Ensure inputs are 0-100
        repair_score = repair_prob * 100 if repair_prob <= 1.0 else repair_prob
        
        final_score = (
            self.weights["location"] * location_score +
            self.weights["visual_change"] * visual_change_score +
            self.weights["repair"] * repair_score +
            self.weights["metadata"] * metadata_score
        )
        
        return round(final_score, 2)
