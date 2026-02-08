try:
    print("Importing modules...")
    from models.segmentation_model import RoadSegmenter
    from models.similarity_model import SimilarityChecker
    from models.siamese_model import SiameseNetwork
    from models.repair_classifier import RepairClassifier
    from services.location_service import LocationService
    from services.fraud_service import FraudService
    from services.scoring_service import ScoringService
    from utils import load_image

    print("Initializing classes...")
    # seg = RoadSegmenter() # Might be slow to load weights, let's skip high-latency loads for syntax check
    # siamese = SiameseNetwork()
    # repair = RepairClassifier()
    
    loc = LocationService()
    fraud = FraudService()
    score = ScoringService()
    
    print("Syntax check passed!")
except Exception as e:
    print(f"Syntax check failed: {e}")
    exit(1)
