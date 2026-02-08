from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import shutil
import os
import io

# Import our modules
from models.segmentation_model import RoadSegmenter
from models.similarity_model import SimilarityChecker
from models.siamese_model import SiameseNetwork
from models.repair_classifier import RepairClassifier
from services.location_service import LocationService
from services.fraud_service import FraudService
from services.scoring_service import ScoringService
from utils import load_image, preprocess_image

# Initialize App
app = FastAPI(title="Road Repair Verification System")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Models & Services (Lazy loading or at startup)
# In production, you'd want to load these once.
segmenter = RoadSegmenter()
similarity_checker = SimilarityChecker()
siamese_net = SiameseNetwork() # Load pretrained weights here if available
repair_classifier = RepairClassifier() # Load finetuned weights
location_service = LocationService()
fraud_service = FraudService()
scoring_service = ScoringService()

class VerificationResponse(BaseModel):
    verified: bool
    confidence_score: float
    location_score: float
    visual_change_score: float
    repair_probability: float
    fraud_flags: List[str]

@app.post("/verify", response_model=VerificationResponse)
async def verify_repair(
    before_image: UploadFile = File(...),
    after_image: UploadFile = File(...),
    before_lat: float = Form(...),
    before_lon: float = Form(...),
    after_lat: float = Form(...),
    after_lon: float = Form(...)
):
    try:
        # 1. Load Images
        before_bytes = await before_image.read()
        after_bytes = await after_image.read()
        
        from PIL import Image
        img1 = Image.open(io.BytesIO(before_bytes)).convert("RGB")
        img2 = Image.open(io.BytesIO(after_bytes)).convert("RGB")
        
        # 2. Location Verification
        loc_result = location_service.verify_location(before_lat, before_lon, after_lat, after_lon)
        location_score = loc_result["score"]
        
        # 3. Fraud Detection (Metadata)
        fraud_result = fraud_service.check_metadata(img1, img2)
        metadata_score = fraud_result["trust_score"]
        flags = fraud_result["flags"]
        
        # 4. Road Segmentation (Focus on road only)
        # Getting road crops to ignore background
        road1 = segmenter.get_road_crop(img1)
        road2 = segmenter.get_road_crop(img2)
        
        # 5. Visual Change Detection
        # Using Siamese Network and SSIM on the road crops
        # Preprocess for models
        input1 = preprocess_image(road1)
        input2 = preprocess_image(road2)
        
        # Siamese forward pass
        # prob is "probability of positive pair" (repair/change)
        prob_change, euc_dist, emb1, emb2 = siamese_net(input1, input2)
        
        # SSIM
        import numpy as np
        ssim_score = similarity_checker.compute_ssim(np.array(road1), np.array(road2))
        
        # Combine SSIM and Siamese for "Visual Change Score"
        # Since Siamese is untrained, we'll rely mainly on SSIM for the logic now.
        # SSIM is usually very high (0.9+) for aligned images.
        # We amplify the difference: a drop from 1.0 to 0.95 is significant.
        # New Formula: Score = (1 - SSIM) * 100 * SCALING_FACTOR
        # If SSIM = 0.9, Diff = 0.1. We want Score ~ 50. So Factor ~ 5.
        
        diff = 1 - ssim_score
        visual_change_score = min(100, diff * 500) # Cap at 100
        
        print(f"Debug: SSIM={ssim_score:.4f}, Diff={diff:.4f}, Score={visual_change_score}")
        
        # 6. Repair Classification
        # Check 'Before' image: Should be DAMAGED (Low repair probability)
        # Check 'After' image: Should be REPAIRED (High repair probability)
        
        prob_before_raw = repair_classifier.predict(road1)
        prob_after_raw = repair_classifier.predict(road2)
        
        # Handle scalar/list returns
        prob_repair_before = float(prob_before_raw) if isinstance(prob_before_raw, (float, int)) else prob_before_raw[1]
        prob_repair_after = float(prob_after_raw) if isinstance(prob_after_raw, (float, int)) else prob_after_raw[1]
        
        # Logic: 
        # If Before image looks repaired (> 0.5), that's suspicious (taking photo of good road?)
        if prob_repair_before > 0.5:
            flags.append(f"Suspicious: 'Before' image looks like good road/patch (Prob: {prob_repair_before:.2f})")
            
        # If After image looks damaged (< 0.5), repair failed
        if prob_repair_after < 0.5:
            flags.append(f"Issue: 'After' image still looks damaged (Prob: {prob_repair_after:.2f})")
            
        repair_prob = prob_repair_after
        
        # 7. Final Scoring
        final_score = scoring_service.calculate_final_score(
            location_score=location_score,
            visual_change_score=visual_change_score,
            repair_prob=repair_prob,
            metadata_score=metadata_score
        )
        
        verified = final_score > 70.0 # Threshold
        
        if not loc_result["valid"]:
            flags.append("Location mismatch > 50m")
            verified = False

        return VerificationResponse(
            verified=verified,
            confidence_score=final_score,
            location_score=location_score,
            visual_change_score=visual_change_score,
            repair_probability=round(repair_prob * 100, 2),
            fraud_flags=flags
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
